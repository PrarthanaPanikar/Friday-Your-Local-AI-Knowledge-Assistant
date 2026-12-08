"""Friday Agent â€” AgentScope 2.0.12 integration.

Phase 4: Replaces Phase 3 OllamaService with AgentScope's native OllamaChatModel
as the single LLM generation layer.

Architecture:
  User question
    â†“
  RAG retrieval (rag.pipeline.query_pipeline)
    â†“
  FridayAgent (AgentScope)
    â”‚ Fixed system prompt: "You are Friday..."
    â”‚ Per-request context: injected via UserMsg + context metadata
    â”‚ Model: OllamaChatModel (Ollama qwen3:1.7b, thinking_enable=False)
    â†“
  Answer + sources

Design decisions:
  1. System prompt is FIXED (not per-request). Each request's context is
     injected via the user message / metadata to prevent leakage.
  2. Single OllamaChatModel instance reused across requests.
  3. Response extraction: TextBlock contents joined (no thinking leak).
  4. Sources: Passed in via metadata, not extracted from model output.
  5. Async: Agent.reply() is async; callers must await.
  6. No tools: toolkit=None for Phase 4.
  7. No streaming: reply() not reply_stream() for simplicity.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from agentscope.agent import Agent
from agentscope.credential import OllamaCredential
from agentscope.message import AssistantMsg, Msg, SystemMsg, UserMsg
from agentscope.model import OllamaChatModel

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


# System prompt: fixed, never changes per request.
SYSTEM_PROMPT = """\
You are Friday, a helpful local AI assistant that answers questions using \
an indexed document library.

**Rules:**
1. Answer ONLY using information found in the provided context.
2. If the context mentions relevant concepts, examples, or definitions related \
to the question, use them to construct a coherent answer. Even if the context \
is incomplete or contains fragments, synthesize what IS present.
3. If the context truly contains NO relevant information (no keywords, no \
related concepts), clearly state: "The provided context does not contain \
information about..."
4. When synthesizing answers from partial information, be transparent about \
what the sources contain and what limitations exist.
5. Never invent facts not supported by the context.
6. Preserve source references (e.g., "(Source 1)") provided in the context.
7. Be concise and direct.
"""


@dataclass
class SourceRef:
    """Reference to a source document."""

    file_name: str
    file_type: str
    pages: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for JSON serialization."""
        return {
            "file_name": self.file_name,
            "file_type": self.file_type,
            "pages": self.pages,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SourceRef:
        """Create from dict."""
        return cls(
            file_name=data["file_name"],
            file_type=data["file_type"],
            pages=data.get("pages", []),
        )


@dataclass
class AnswerResult:
    """Result of Friday agent's answer generation."""

    text: str
    sources: list[SourceRef]
    model: str
    eval_count: int | None = None


class FridayAgent:
    """Friday agent using AgentScope 2.0.12 OllamaChatModel.

    Single-instance agent that answers user questions using RAG context.
    Thread-safe (async) and request-isolated (context passed per-call).
    """

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize FridayAgent.

        Args:
            settings: Backend configuration. If None, uses get_settings().
        """
        if settings is None:
            settings = get_settings()
        self._settings = settings
        self._agent: Agent | None = None
        self._lock = asyncio.Lock()
        # Serializes generation: a shared Agent accumulates conversation
        # state, so only one reply may run at a time (cleared per request).
        self._generation_lock = asyncio.Lock()

    async def _ensure_initialized(self) -> None:
        """Lazy-initialize the agent (async-safe singleton pattern)."""
        if self._agent is not None:
            return

        async with self._lock:
            # Double-check after acquiring lock
            if self._agent is not None:
                return

            logger.info("Initializing FridayAgent with OllamaChatModel")

            # Create Ollama credential
            cred = OllamaCredential(
                id="ollama_local",
                name="Local Ollama",
                host=self._settings.ollama_host,
            )

            # Create OllamaChatModel with thinking suppression
            model = OllamaChatModel(
                credential=cred,
                model=self._settings.ollama_model,
                parameters=OllamaChatModel.Parameters(
                    thinking_enable=False,  # Suppress chain-of-thought
                    temperature=self._settings.ollama_temperature,
                    # num_predict: must be generous â€” a low cap makes the
                    # model spend every token on thinking and return an
                    # empty answer (verified in Phase 3).
                    max_tokens=self._settings.ollama_num_predict,
                ),
                stream=False,  # Non-streaming for Phase 4
                max_retries=3,  # Number of retries, not timeout
                context_size=32768,
            )

            # Create Agent with fixed system prompt, no toolkit
            self._agent = Agent(
                name="friday",
                system_prompt=SYSTEM_PROMPT,
                model=model,
                toolkit=None,  # No tools for Phase 4
            )

            logger.info("FridayAgent initialized successfully")

    async def answer_question(
        self,
        question: str,
        context: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> AnswerResult:
        """Answer a question using provided RAG context.

        Args:
            question: User's question (non-empty, stripped).
            context: RAG-retrieved context (can be empty; model will state so).
            sources: List of source references from RAG (default: empty list).

        Returns:
            AnswerResult with text, sources, model info.

        Raises:
            ValueError: If question is empty/whitespace-only.
            RuntimeError: If Ollama is unavailable or model missing.
            Exception: Other unexpected errors from AgentScope/Ollama.
        """
        # Validation
        if not question or not question.strip():
            raise ValueError("Question must be non-empty and non-whitespace")

        # Ensure agent is initialized
        await self._ensure_initialized()

        # Default sources
        if sources is None:
            sources = []

        # Convert sources to SourceRef objects
        source_refs = [SourceRef.from_dict(s) for s in sources]

        # Build user message with context and sources
        # (System prompt is fixed; context is per-request to prevent leakage)
        user_message_text = self._build_user_message(question, context, sources)

        logger.debug(f"User question: {question[:100]}")
        logger.debug(f"Context length: {len(context)}")
        logger.debug(f"Sources count: {len(sources)}")

        # Serialize: the underlying AgentScope Agent keeps conversation
        # state (self.state.context), so concurrent replies on one instance
        # would interleave. Clear the per-request context under the
        # generation lock to guarantee isolation.
        async with self._generation_lock:
            self._reset_agent_context()

            try:
                # Create messages: system prompt already in agent, add user message
                user_msg = UserMsg(content=user_message_text, name="user")

                # Call agent (async)
                # Note: Agent.reply() is async; we await it
                response_msg = await self._agent.reply(user_msg)

                # Extract answer text from response
                answer_text = self._extract_text(response_msg)

                # Extract model info (try to get from response usage)
                model_name = self._settings.ollama_model
                eval_count = None
                if response_msg.usage:
                    # AgentScope ChatUsage has completion_tokens, etc.
                    eval_count = getattr(response_msg.usage, "completion_tokens", None)

                logger.info(f"Answer generated: {len(answer_text)} chars")

                return AnswerResult(
                    text=answer_text,
                    sources=source_refs,
                    model=model_name,
                    eval_count=eval_count,
                )

            except Exception as e:
                logger.error(f"Error generating answer: {e}", exc_info=True)
                raise
            finally:
                # Always clear so the next request starts fresh, even if
                # this reply failed partway.
                self._reset_agent_context()

    def _reset_agent_context(self) -> None:
        """Clear the shared Agent's conversation context.

        Live-verified (Phase 5 audit): AgentScope's Agent appends every
        incoming and reply message to ``state.context`` and it persists
        across reply() calls.  Without clearing, request N's RAG context
        would be visible to request N+1.  Clearing the list restores
        stateless, per-request isolation.
        """
        if self._agent is not None and getattr(self._agent, "state", None) is not None:
            self._agent.state.context.clear()

    def _build_user_message(
        self,
        question: str,
        context: str,
        sources: list[dict[str, Any]],
    ) -> str:
        """Build user message with context and sources injected.

        This prevents context leakage by passing RAG data per-request,
        not in the fixed system prompt.

        Args:
            question: User's question.
            context: RAG-retrieved context.
            sources: Source references.

        Returns:
            Formatted message string.
        """
        # Format context section
        if context.strip():
            context_section = f"## Retrieved Context\n{context}"
        else:
            context_section = "## Retrieved Context\n(No context was retrieved.)"

        # Format sources section
        if sources:
            sources_text = "\n".join(
                f"  - {s['file_name']} ({s['file_type']})"
                for s in sources
            )
            sources_section = f"## Sources\n{sources_text}"
        else:
            sources_section = "## Sources\n(No sources available.)"

        # Build final message
        message = f"""{context_section}

{sources_section}

## Your Question
{question}

Please answer the above question using only the provided context. If the context \
does not contain the answer, clearly state that."""

        return message

    def _extract_text(self, msg: Msg) -> str:
        """Extract text from an AgentScope Msg's content blocks.

        AgentScope Msg.content is a list of content blocks (TextBlock,
        ThinkingBlock, etc.). Extract only TextBlock contents, ignoring
        thinking blocks (which should be empty with thinking_enable=False,
        but we're defensive).

        Args:
            msg: AgentScope Msg from agent.reply().

        Returns:
            Concatenated text from TextBlocks, stripped.
        """
        from agentscope.message import TextBlock, ThinkingBlock

        text_parts = []

        # msg.content is a list of content blocks
        if msg.content:
            for block in msg.content:
                # Only extract TextBlock; ignore ThinkingBlock (should be empty anyway)
                if isinstance(block, TextBlock):
                    if block.text:
                        text_parts.append(block.text)
                elif isinstance(block, ThinkingBlock):
                    # Defensive: log if thinking appears (shouldn't happen with
                    # thinking_enable=False)
                    if block.text:
                        logger.warning(
                            f"Unexpected thinking block in response: {block.text[:100]}"
                        )

        result = "\n".join(text_parts).strip()
        return result if result else ""


# Singleton instance (lazy-initialized)
_friday_agent: FridayAgent | None = None
_friday_agent_lock = asyncio.Lock()


async def get_friday_agent(settings: Settings | None = None) -> FridayAgent:
    """Get or create the singleton FridayAgent instance.

    Args:
        settings: Optional settings override (normally uses get_settings()).

    Returns:
        Initialized FridayAgent instance.
    """
    global _friday_agent

    if _friday_agent is None:
        async with _friday_agent_lock:
            if _friday_agent is None:
                _friday_agent = FridayAgent(settings)
                await _friday_agent._ensure_initialized()

    return _friday_agent
