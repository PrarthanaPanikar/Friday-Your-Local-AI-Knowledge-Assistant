"""Shared dependencies for the Friday API.

The FridayAgent is expensive to create (loads the AgentScope Agent and its
Ollama client), so exactly one instance is created per process and reused
for every request.  Request isolation is guaranteed inside FridayAgent
(it clears the underlying Agent's conversation context per request under a
generation lock), so a shared instance is safe.

The OllamaService is reused only for its ``health()`` check â€” never for
chat generation (FridayAgent is the single generation layer).
"""

from __future__ import annotations

import asyncio

from fastapi import Request

from app.agent import FridayAgent, get_friday_agent
from app.services.ollama_service import OllamaService, get_ollama_service

_agent: FridayAgent | None = None
_agent_lock = asyncio.Lock()


async def get_agent() -> FridayAgent:
    """Return the process-wide FridayAgent (created on first use).

    Tests can override via ``app.dependency_overrides[get_agent]``.
    """
    global _agent
    if _agent is None:
        async with _agent_lock:
            if _agent is None:
                _agent = await get_friday_agent()
    return _agent


def get_health_service() -> OllamaService:
    """Return the process-wide OllamaService (used for /health only)."""
    return get_ollama_service()


def reset_agent() -> None:
    """Reset the shared agent â€” used by tests to force re-creation."""
    global _agent
    _agent = None
