"""Ollama service â€” grounded answer generation via the local Ollama API.

This is Phase 3's single LLM boundary.  It receives an already-retrieved RAG
context and a user question, builds a grounding prompt, calls Ollama's
``/api/generate`` endpoint, and returns the answer together with the source
references it was given.  It performs **no retrieval of its own**.

Verified Ollama behaviour (Ollama 0.40.21, qwen3:1.7b)
------------------------------------------------------
* ``qwen3:1.7b`` is a *thinking* model: chain-of-thought arrives in
  ``data["thinking"]`` and the final answer in ``data["response"]``.
* The request option ``"think": false`` disables reasoning and puts the
  whole output into ``response``.  The ``/no_think`` prompt tag does NOT
  work on this Ollama version.
* A nonexistent model returns HTTP 404 with ``{"error": "model ... not found"}``.
* ``num_predict`` must be generous (default 1024) â€” a low cap makes the
  model spend every token on thinking and return an empty answer.

Error model
-----------
The service raises typed exceptions so callers (Phase 5 endpoints) can map
them to clean HTTP responses:

* ``OllamaUnavailableError``  â€” connection refused / timeout / server down.
* ``OllamaModelMissingError`` â€” HTTP 404: the configured model is not pulled.
* ``OllamaGenerationError``  â€” any other unexpected failure, including an
                               empty answer from the model.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

# The single prompt template used for grounded generation.  It instructs the
# model to use only the supplied context, refuse to invent facts, state
# clearly when the context is insufficient, and keep the source labels.
SYSTEM_INSTRUCTIONS = """\
You are Friday, a helpful local AI assistant that answers questions using \
an indexed document library.

Rules:
1. Answer the user's question using ONLY the document context provided below.
2. Do not invent facts. If the context does not contain the answer, say \
exactly: "The indexed documents do not contain enough information to \
answer this question." then briefly state what the documents do cover.
3. When you use information from the context, refer to its source label, \
e.g. (Source 1), (Source 2), matching the labels in the context.
4. Be concise and clear. Write the final answer only."""

_PROMPT_TEMPLATE = """\
{instructions}

--- DOCUMENT CONTEXT ---
{context}
--- END OF CONTEXT ---

Question: {question}

Answer (cite sources as (Source n) where used):"""


class OllamaError(Exception):
    """Base class for all Ollama service errors."""


class OllamaUnavailableError(OllamaError):
    """Ollama is not reachable (connection refused, timeout, server down)."""


class OllamaModelMissingError(OllamaError):
    """The configured model is not present on the Ollama server."""


class OllamaGenerationError(OllamaError):
    """Generation failed or produced an empty answer."""


@dataclass
class GenerationResult:
    """One grounded answer plus the references it was based on.

    Attributes
    ----------
    answer:     The generated text (never contains chain-of-thought).
    sources:    The reference dicts passed in by the caller â€” unchanged.
                Stored here so API layers can return them alongside the
                answer without re-deriving them.
    model:      The Ollama model that produced the answer.
    eval_count: Number of tokens the model generated (from Ollama metrics).
    """

    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    eval_count: int = 0


class OllamaService:
    """Thin, synchronous client for Ollama's local generation API.

    Parameters
    ----------
    settings:
        Backend settings; defaults to ``get_settings()``.
    client:
        Optional pre-built ``httpx.Client``.  Tests inject a mock transport
        here; production leaves it None and a client is created lazily.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client = client

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def health(self) -> dict[str, Any]:
        """Check Ollama connectivity and whether the configured model exists.

        Returns a dict with:
          ``available``  â€” True when the API responds.
          ``model_ready`` â€” True when the configured model is installed.
          ``models``      â€” List of installed model names.
        Never raises; connection failures produce ``available: False``.
        """
        try:
            response = self._request(
                "GET",
                "/api/tags",
                timeout=5.0,
            )
        except OllamaUnavailableError as exc:
            return {
                "available": False,
                "model_ready": False,
                "models": [],
                "error": str(exc),
            }
        models = [m.get("name", "") for m in response.get("models", [])]
        return {
            "available": True,
            "model_ready": self._settings.ollama_model in models,
            "models": models,
        }

    def generate_grounded_answer(
        self,
        question: str,
        context: str,
        sources: list[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        """Generate an answer to *question* grounded in *context*.

        Args:
            question: The user's natural-language question.
            context:  Formatted RAG context block (from
                      ``rag.retrieval.build_context``).  May be empty when
                      retrieval found nothing â€” the service still asks the
                      model, using a prompt that instructs it to say the
                      documents do not contain the answer.
            sources:  Source reference dicts to attach to the result.

        Returns:
            ``GenerationResult`` with the answer and unchanged sources.

        Raises:
            OllamaUnavailableError: Ollama could not be reached in time.
            OllamaModelMissingError: The configured model is not installed.
            OllamaGenerationError: Generation failed or returned no text.
        """
        if not question.strip():
            raise OllamaGenerationError("Question must not be empty.")

        prompt = self._build_prompt(question, context)

        payload: dict[str, Any] = {
            "model": self._settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            # Verified: "think": false routes the entire output into
            # data["response"] and leaves data["thinking"] empty.
            "think": False,
            "options": {
                "temperature": self._settings.ollama_temperature,
                "num_predict": self._settings.ollama_num_predict,
            },
        }

        data = self._request(
            "POST",
            "/api/generate",
            json_body=payload,
            timeout=self._settings.ollama_timeout,
        )

        answer = (data.get("response") or "").strip()
        if not answer:
            raise OllamaGenerationError(
                "Ollama returned an empty answer (the model may have spent "
                "its token budget on reasoning; try increasing "
                "OLLAMA_NUM_PREDICT)."
            )

        return GenerationResult(
            answer=answer,
            sources=list(sources or []),
            model=data.get("model", self._settings.ollama_model),
            eval_count=int(data.get("eval_count", 0) or 0),
        )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _build_prompt(self, question: str, context: str) -> str:
        """Assemble the grounding prompt.

        Empty / missing context is replaced with an explicit statement so the
        model knows there is nothing to draw on and follows rule 2.
        """
        effective_context = (
            context.strip()
            if context and context.strip()
            else "(No relevant document context was found for this question.)"
        )
        return _PROMPT_TEMPLATE.format(
            instructions=SYSTEM_INSTRUCTIONS,
            context=effective_context,
            question=question.strip(),
        )

    def _request(
        self,
        method: str,
        path: str,
        timeout: float,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Perform one HTTP request to Ollama, mapping errors to typed ones."""
        url = f"{self._settings.ollama_host.rstrip('/')}{path}"
        if self._client is None:
            client = httpx.Client(timeout=timeout)
            should_close = True
        else:
            client = self._client
            should_close = False

        try:
            response = client.request(method, url, json=json_body, timeout=timeout)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout,
                httpx.WriteTimeout, httpx.PoolTimeout, httpx.RemoteProtocolError) as exc:
            raise OllamaUnavailableError(
                f"Cannot reach Ollama at {self._settings.ollama_host}: "
                f"{type(exc).__name__}"
            ) from exc
        finally:
            if should_close:
                client.close()

        # Live-verified: Ollama returns HTTP 404 with a body of
        # {"error": "model '<name>' not found"} when the model is missing.
        # Match the specific model name so a generic 404 (e.g. a bad path)
        # is not misclassified.
        if response.status_code == 404 and (
            f"model '{self._settings.ollama_model}' not found" in response.text
        ):
            raise OllamaModelMissingError(
                f"Model '{self._settings.ollama_model}' is not installed on "
                f"Ollama at {self._settings.ollama_host}. "
                f"Run: ollama pull {self._settings.ollama_model}"
            )
        if response.status_code >= 400:
            raise OllamaGenerationError(
                f"Ollama returned HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise OllamaGenerationError(
                "Ollama returned a non-JSON response."
            ) from exc


# Module-level singleton accessor (one client per process).
_service: OllamaService | None = None


def get_ollama_service() -> OllamaService:
    """Return the process-wide OllamaService instance."""
    global _service
    if _service is None:
        _service = OllamaService()
    return _service
