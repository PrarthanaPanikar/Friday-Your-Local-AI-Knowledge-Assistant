"""GET /health â€” backend, Ollama, and RAG index status.

Ollama availability is checked by reusing the Phase 3 OllamaService's
``health()`` method (HTTP GET /api/tags) â€” it is never used for chat
generation.  Both checks are synchronous, so they run in a worker thread.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, Depends

from app.dependencies import get_health_service
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


@router.get("/health")
async def health(
    service: OllamaService = Depends(get_health_service),
) -> dict:
    """Report backend status plus Ollama and RAG readiness."""
    # Ollama check (sync HTTP) off the event loop.
    ollama_status = await asyncio.to_thread(service.health)

    # RAG check: open the vector store and read its count (sync, off-loop).
    rag_status: dict = {"available": False, "indexed_chunks": 0}
    try:
        def _rag_info() -> dict:
            from rag.vector_store import get_vector_store

            store = get_vector_store()
            info = store.get_collection_info()
            return {"available": True, "indexed_chunks": info["count"]}

        rag_status = await asyncio.to_thread(_rag_info)
    except Exception as exc:
        logger.error("RAG health check failed: %s", exc)

    degraded = not ollama_status.get("available") or not ollama_status.get(
        "model_ready"
    )

    return {
        "status": "degraded" if degraded else "ok",
        "ollama": {
            "available": ollama_status.get("available", False),
            "model_ready": ollama_status.get("model_ready", False),
            "models": ollama_status.get("models", []),
        },
        "rag": rag_status,
    }
