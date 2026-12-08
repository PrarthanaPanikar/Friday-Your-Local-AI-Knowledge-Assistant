"""Stages F and G â€” retrieval and context preparation.

Stage F: query the vector store and return ranked, threshold-filtered chunks.
Stage G: assemble the retrieved chunks into a context string for the LLM.

Distance / threshold semantics
-------------------------------
ChromaDB cosine space stores  ``distance = 1 âˆ’ cosine_similarity``  (range 0â€¦2).

  distance 0.0 â†’ cosine_sim 1.0  (identical)
  distance 1.0 â†’ cosine_sim 0.0  (orthogonal / unrelated)
  distance 2.0 â†’ cosine_sim âˆ’1.0 (opposite)

**We keep a chunk only when ``distance < threshold``.**
A lower threshold is stricter (higher minimum similarity required).

The default threshold exposed in the API is ``0.7``, which corresponds to
``cosine_sim > 0.3`` â€” moderate relevance.  Callers can tighten this (e.g.
``0.5`` for high-precision retrieval) or loosen it (``1.0`` to include any
positive similarity).

Public API
----------
``RetrievedChunk``          â€” dataclass holding one result with full metadata.
``retrieve(query, ...)``    â€” Stage F: embed + search + threshold filter.
``build_context(chunks, â€¦)``â€” Stage G: format chunks into a prompt-ready string.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from rag.config import Settings, get_settings
from rag.embeddings import embed_texts
from rag.vector_store import ChromaVectorStore, QueryResult, get_vector_store

logger = logging.getLogger(__name__)

# Default distance threshold (keep chunks where distance < this value).
# distance 0.7 â‰ˆ cosine_sim 0.3  (moderate relevance).
# Overrideable via the RAG_SIMILARITY_THRESHOLD env var.
_DEFAULT_THRESHOLD = 0.7


def _default_threshold() -> float:
    """Read threshold from env, fall back to 0.7."""
    raw = os.environ.get("RAG_SIMILARITY_THRESHOLD", "").strip()
    if raw:
        try:
            value = float(raw)
            if 0.0 <= value <= 2.0:
                return value
            logger.warning(
                "RAG_SIMILARITY_THRESHOLD=%r is outside [0, 2]; using default 0.7.", raw
            )
        except ValueError:
            logger.warning(
                "RAG_SIMILARITY_THRESHOLD=%r is not a float; using default 0.7.", raw
            )
    return _DEFAULT_THRESHOLD


@dataclass
class RetrievedChunk:
    """One chunk returned by ``retrieve``, with full provenance.

    Attributes
    ----------
    chunk_id:       Stable chunk identifier (``source::p<page>::c<idx>``).
    text:           The chunk text.
    distance:       Cosine distance from the query (lower = more similar).
    similarity:     ``1 âˆ’ distance``.  Convenience field for display.
    source:         Relative-posix path of the originating file.
    file_name:      Basename of the originating file.
    file_type:      File extension without the dot (``"pdf"``, ``"txt"``â€¦).
    page:           1-based page number for PDFs; ``None`` for other types.
    chunk_index:    0-based chunk index within the source document.
    chunk_total:    Total chunks from the same source document.
    metadata:       Full raw metadata dict from ChromaDB.
    """

    chunk_id: str
    text: str
    distance: float
    similarity: float
    source: str
    file_name: str
    file_type: str
    page: int | None
    chunk_index: int
    chunk_total: int
    metadata: dict[str, Any]


def _query_result_to_retrieved(result: QueryResult) -> RetrievedChunk:
    meta = result.metadata
    return RetrievedChunk(
        chunk_id=result.chunk_id,
        text=result.text,
        distance=result.distance,
        similarity=round(1.0 - result.distance, 6),
        source=meta.get("source", ""),
        file_name=meta.get("file_name", ""),
        file_type=meta.get("file_type", ""),
        page=meta.get("page"),          # int or None
        chunk_index=int(meta.get("chunk_index", 0)),
        chunk_total=int(meta.get("chunk_total", 1)),
        metadata=meta,
    )


def retrieve(
    query: str,
    settings: Settings | None = None,
    store: ChromaVectorStore | None = None,
    top_k: int | None = None,
    threshold: float | None = None,
) -> list[RetrievedChunk]:
    """Embed *query*, search the vector store, and return filtered results.

    Args:
        query:     Natural-language question or search string.
        settings:  Pipeline settings; uses ``get_settings()`` when omitted.
        store:     Vector store to search; uses ``get_vector_store()`` if None.
        top_k:     Maximum chunks to return (overrides ``Settings.top_k``).
        threshold: Maximum cosine distance to accept (lower = stricter).
                   Overrides ``RAG_SIMILARITY_THRESHOLD`` env var when given.

    Returns:
        List of ``RetrievedChunk`` sorted by ascending distance (best first),
        filtered to those with ``distance < threshold``.  Returns an empty
        list when the store is empty or no chunks pass the threshold.
    """
    settings = settings or get_settings()
    store = store or get_vector_store(settings)
    effective_top_k = top_k if top_k is not None else settings.top_k
    effective_threshold = threshold if threshold is not None else _default_threshold()

    if not query.strip():
        logger.warning("retrieve() called with an empty query; returning [].")
        return []

    # Embed the query (single text â€” returns a one-element list).
    query_vectors = embed_texts([query], settings)
    if not query_vectors:
        return []
    query_embedding = query_vectors[0]

    # Query the vector store (fetch more than top_k so threshold filtering
    # has headroom without a second round-trip).
    fetch_n = max(effective_top_k * 2, effective_top_k + 10)
    raw_results: list[QueryResult] = store.query(query_embedding, n_results=fetch_n)

    if not raw_results:
        return []

    # Apply threshold filter: keep only results where distance < threshold.
    # ChromaDB already returns results sorted by ascending distance, so the
    # filtered list is already in best-first order.
    filtered = [
        _query_result_to_retrieved(r)
        for r in raw_results
        if r.distance < effective_threshold
    ]

    # Trim to top_k.
    return filtered[:effective_top_k]


# ------------------------------------------------------------------ #
# Stage G â€” context preparation
# ------------------------------------------------------------------ #

_CONTEXT_HEADER = "[Source {n}: {file_name}{page_info}]"
_CONTEXT_SEPARATOR = "\n\n---\n\n"


def build_context(
    chunks: list[RetrievedChunk],
    max_chars: int = 4000,
) -> str:
    """Format retrieved chunks into a context block for the LLM prompt.

    Each chunk is prefixed with a source reference:

        [Source 1: paper.pdf, page 3]
        <chunk text>

        ---

        [Source 2: ml_intro.txt]
        <chunk text>

    Args:
        chunks:    Ordered list of ``RetrievedChunk`` (best-first).
        max_chars: Soft character limit for the whole context block.  Chunks
                   are added in order until the limit would be exceeded; the
                   last chunk that fits is included in full.  Set to 0 or a
                   negative value to include all chunks without truncation.

    Returns:
        A formatted context string, or an empty string if *chunks* is empty.
    """
    if not chunks:
        return ""

    sections: list[str] = []
    total_chars = 0

    for n, chunk in enumerate(chunks, start=1):
        page_info = f", page {chunk.page}" if chunk.page is not None else ""
        header = _CONTEXT_HEADER.format(
            n=n,
            file_name=chunk.file_name or chunk.source,
            page_info=page_info,
        )
        section = f"{header}\n{chunk.text}"

        if max_chars > 0 and total_chars + len(section) > max_chars and sections:
            # We already have at least one section; stop here rather than
            # producing a truncated section that might cut mid-sentence.
            break

        sections.append(section)
        total_chars += len(section)

    return _CONTEXT_SEPARATOR.join(sections)


def build_source_references(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    """Return a JSON-serialisable list of source references for the API.

    De-duplicates by ``source`` so that multiple chunks from the same file
    appear as a single citation with a list of page numbers.

    Returns:
        List of dicts, one per unique source file, sorted by the first
        occurrence of that file in *chunks*.  Each dict has:
        ``source``, ``file_name``, ``file_type``, ``pages`` (list[int] or []).
    """
    seen: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for chunk in chunks:
        src = chunk.source
        if src not in seen:
            seen[src] = {
                "source": src,
                "file_name": chunk.file_name,
                "file_type": chunk.file_type,
                "pages": [],
            }
            order.append(src)
        if chunk.page is not None and chunk.page not in seen[src]["pages"]:
            seen[src]["pages"].append(chunk.page)

    return [seen[s] for s in order]
