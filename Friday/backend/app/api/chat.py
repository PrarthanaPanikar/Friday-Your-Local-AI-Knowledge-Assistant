"""POST /api/chat â€” the single chat endpoint.

Flow (exactly one LLM generation call per request):
  1. Validate the question (Pydantic â€” 422 on bad input).
  2. Retrieve RAG context (synchronous pipeline run in a worker thread so
     the event loop is never blocked).
  3. Pass context + sources to the shared FridayAgent (AgentScope) which
     makes the single call to Ollama qwen3:1.7b.
  4. Return answer + sources + model + retrieval_details (Phase 7A) as JSON.

Error mapping (no stack traces or internals leaked):
  422  invalid question (empty, whitespace, too long)
  503  Ollama unreachable (httpx.ConnectError / timeouts)
  503  Ollama model missing (ollama.ResponseError, 404 'not found')
  502  RAG retrieval failure
  500  unexpected internal error
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import ollama
from fastapi import APIRouter, Depends, HTTPException

from app.agent import AnswerResult, FridayAgent
from app.dependencies import get_agent
from app.retrieval_presenter import build_retrieval_details
from app.schemas.chat import ChatRequest, ChatResponse, SourceOut

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@router.post("/api/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    agent: FridayAgent = Depends(get_agent),
) -> ChatResponse:
    """Answer a question grounded in the indexed documents."""
    question = request.question

    # ---- 2. RAG retrieval (Stages F-G), off the event loop --------------
    try:
        from rag.pipeline import query_pipeline

        rag_result = await asyncio.to_thread(query_pipeline, question)
    except Exception as exc:
        logger.error("RAG retrieval failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=502,
            detail="Document retrieval failed. The knowledge base may be "
                   "unavailable.",
        ) from exc

    # ---- 3. Single LLM generation through FridayAgent ------------------
    try:
        result: AnswerResult = await agent.answer_question(
            question=question,
            context=rag_result.context,
            sources=rag_result.sources,
        )
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout,
            httpx.WriteTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError) as exc:
        logger.error("Ollama unreachable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="The local Ollama service is unavailable. Please start "
                   "Ollama and retry.",
        ) from exc
    except ollama.ResponseError as exc:
        if "not found" in str(exc).lower():
            logger.error("Ollama model missing: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="The configured model is not installed on Ollama. "
                       "Run 'ollama pull qwen3:1.7b' and retry.",
            ) from exc
        logger.error("Ollama generation error: %s", exc)
        raise HTTPException(
            status_code=502,
            detail="Answer generation failed on the model service.",
        ) from exc
    except ValueError as exc:
        # FridayAgent guards empty questions (Pydantic normally catches
        # these first; this is defense in depth).
        logger.warning("Invalid question rejected: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Unexpected chat failure: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="An unexpected internal error occurred.",
        ) from exc

    # ---- 4. Response (Phase 7A: include retrieval details) -----------
    return ChatResponse(
        answer=result.text,
        sources=[
            SourceOut(
                file_name=s.file_name,
                file_type=s.file_type,
                pages=list(s.pages),
            )
            for s in result.sources
        ],
        model=result.model,
        retrieval_details=build_retrieval_details(rag_result.chunks),
    )
