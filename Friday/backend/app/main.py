"""Friday FastAPI application entry point.

Run (development):
    uv run uvicorn app.main:app --reload --port 8000

The app mounts two routers:
  GET  /health   â€” backend, Ollama, and RAG status.
  POST /api/chat â€” question â†’ RAG retrieval â†’ FridayAgent (single LLM
                    generation call) â†’ answer + sources.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, health
from app.dependencies import get_agent

logger = logging.getLogger(__name__)

# Load Friday/.env so that RAG_* variables (chunk size, overlap, threshold)
# reach rag.config.get_settings() which reads from os.environ directly.
# This must run before any import that calls get_settings().
_env_file = Path(__file__).resolve().parents[2] / ".env"  # Friday/.env
load_dotenv(_env_file, override=False)  # override=False: OS env always wins


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown hooks.

    Startup eagerly initialises the shared FridayAgent so the first chat
    request does not pay the AgentScope setup cost.  Shutdown clears the
    reference so a fresh process builds a new agent.
    """
    # Startup: pre-warm the shared agent (AgentScope objects only; no
    # network call happens here).
    try:
        await get_agent()
        logger.info("FridayAgent pre-initialised at startup")
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("FridayAgent pre-init failed (will retry lazily): %s", exc)

    yield

    # Shutdown: drop the shared agent.
    from app import dependencies

    dependencies._agent = None
    logger.info("FridayAgent released at shutdown")


app = FastAPI(
    title="Friday API",
    description="Local RAG-powered AI assistant (Ollama qwen3:1.7b + AgentScope).",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow the Vite dev server and any local frontend origin.
# For production, replace "*" with the specific deployed origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(chat.router)


@app.get("/")
async def root() -> dict:
    """Service banner."""
    return {"name": "Friday API", "docs": "/docs", "health": "/health"}
