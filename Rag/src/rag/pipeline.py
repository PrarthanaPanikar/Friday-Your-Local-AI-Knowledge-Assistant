"""RAG pipeline orchestrator â€” Stages A through G.

This module is the single entry point the backend (Phase 5) calls.  It wires
together all pipeline stages without duplicating their logic:

  Stage A  ingestion.ingest_documents        (existing module, unchanged)
  Stage B  cleaning.clean_documents
  Stage C  chunking.chunk_documents
  Stage D  embeddings.embed_texts
  Stage E  vector_store.ChromaVectorStore.upsert_chunks
  Stage F  retrieval.retrieve
  Stage G  retrieval.build_context

Two public functions are provided:

``run_pipeline(paths, force_reindex, settings)``
    Ingest â†’ clean â†’ chunk â†’ embed â†’ store.  Skips unchanged files unless
    ``force_reindex=True``.  Returns an ``IndexResult`` describing what
    happened.

``query_pipeline(question, top_k, threshold, settings)``
    Embed query â†’ retrieve â†’ build context.  Returns a ``QueryResult``
    with the retrieved chunks and formatted context string ready for the LLM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag.chunking import chunk_documents
from rag.cleaning import clean_documents
from rag.config import Settings, get_settings
from rag.embeddings import embed_texts
from rag.ingestion import (
    FileStatus,
    IngestionManifest,
    IngestionResult,
    ingest_documents,
)
from rag.retrieval import RetrievedChunk, build_context, build_source_references, retrieve
from rag.vector_store import ChromaVectorStore, get_vector_store

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# Result types
# ------------------------------------------------------------------ #

@dataclass
class IndexResult:
    """Summary of one ``run_pipeline`` call."""

    # Counts from ingestion
    loaded: int = 0
    unchanged: int = 0
    skipped: int = 0        # duplicates + unsupported + empty + failed
    deleted_sources: list[str] = field(default_factory=list)

    # Counts from downstream stages
    documents_cleaned: int = 0
    chunks_produced: int = 0
    chunks_indexed: int = 0

    # Per-file reports from ingestion (FileReport objects)
    ingestion_reports: list[Any] = field(default_factory=list)

    @property
    def total_files_seen(self) -> int:
        return len(self.ingestion_reports)


@dataclass
class QueryResult:
    """Result of one ``query_pipeline`` call."""

    question: str
    chunks: list[RetrievedChunk]
    context: str                     # formatted context block for the LLM
    sources: list[dict[str, Any]]    # de-duplicated source references


# ------------------------------------------------------------------ #
# Indexing pipeline (Stages A-E)
# ------------------------------------------------------------------ #

def run_pipeline(
    paths: list[str | Path] | None = None,
    force_reindex: bool = False,
    settings: Settings | None = None,
    store: ChromaVectorStore | None = None,
) -> IndexResult:
    """Run the full ingestion â†’ indexing pipeline.

    Args:
        paths:          Specific files or folders to process.  ``None`` uses
                        the folders configured in ``Settings`` (pdf_dir and
                        text_dir).
        force_reindex:  When ``True``, ignore the ingestion manifest and
                        re-process all files.  When ``False`` (default),
                        unchanged files (same content hash) are skipped.
        settings:       Pipeline settings; uses ``get_settings()`` if omitted.
        store:          Vector store to write to; uses ``get_vector_store()``
                        if omitted.  Pass an ephemeral client in tests.

    Returns:
        ``IndexResult`` describing files seen, cleaned, chunked and indexed.
    """
    settings = settings or get_settings()
    store = store or get_vector_store(settings)

    result = IndexResult()

    # --- Stage A: ingestion -------------------------------------------
    manifest = IngestionManifest.default(settings)
    effective_manifest = None if force_reindex else manifest

    ingestion_result: IngestionResult = ingest_documents(
        settings=settings,
        paths=paths,
        manifest=effective_manifest,
    )

    result.ingestion_reports = ingestion_result.reports

    loaded_reports = ingestion_result.by_status(FileStatus.LOADED)
    result.loaded = len(loaded_reports)
    result.unchanged = len(ingestion_result.by_status(FileStatus.UNCHANGED))
    result.skipped = (
        len(ingestion_result.by_status(FileStatus.DUPLICATE))
        + len(ingestion_result.by_status(FileStatus.UNSUPPORTED))
        + len(ingestion_result.by_status(FileStatus.EMPTY))
        + len(ingestion_result.by_status(FileStatus.FAILED))
        + len(ingestion_result.by_status(FileStatus.MISSING))
    )

    if not ingestion_result.documents:
        logger.info(
            "Pipeline: no new documents to index (%d unchanged, %d skipped).",
            result.unchanged,
            result.skipped,
        )
        return result

    # For each newly loaded file, delete its old chunks so re-indexing
    # replaces rather than accumulates.
    for report in loaded_reports:
        deleted = store.delete_by_source(report.path)
        if deleted:
            result.deleted_sources.append(report.path)
            logger.debug("Deleted %d old chunk(s) for '%s'.", deleted, report.path)

    # --- Stage B: cleaning --------------------------------------------
    cleaned_docs = clean_documents(ingestion_result.documents)
    result.documents_cleaned = len(cleaned_docs)

    if not cleaned_docs:
        logger.warning("Pipeline: all documents were empty after cleaning.")
        return result

    # --- Stage C: chunking --------------------------------------------
    chunks = chunk_documents(cleaned_docs, settings)
    result.chunks_produced = len(chunks)

    if not chunks:
        logger.warning("Pipeline: chunking produced no chunks.")
        return result

    # --- Stage D: embeddings ------------------------------------------
    texts = [c.page_content for c in chunks]
    embeddings = embed_texts(texts, settings)

    # --- Stage E: vector store ----------------------------------------
    store.upsert_chunks(chunks, embeddings)
    result.chunks_indexed = len(chunks)

    # --- Update manifest (only after successful indexing) -------------
    for report in loaded_reports:
        try:
            manifest.record(report)
        except ValueError as exc:
            logger.warning("Could not record manifest entry for '%s': %s", report.path, exc)
    manifest.save()

    logger.info(
        "Pipeline complete: %d file(s) indexed, %d chunk(s) stored.",
        result.loaded,
        result.chunks_indexed,
    )
    return result


# ------------------------------------------------------------------ #
# Retrieval pipeline (Stages F-G)
# ------------------------------------------------------------------ #

def query_pipeline(
    question: str,
    top_k: int | None = None,
    threshold: float | None = None,
    max_context_chars: int = 4000,
    settings: Settings | None = None,
    store: ChromaVectorStore | None = None,
) -> QueryResult:
    """Retrieve relevant chunks and prepare context for the LLM.

    Args:
        question:          User's natural-language question.
        top_k:             Maximum chunks to retrieve (overrides Settings).
        threshold:         Cosine-distance upper bound (overrides env var).
        max_context_chars: Soft character limit for the assembled context.
        settings:          Pipeline settings.
        store:             Vector store to search.

    Returns:
        ``QueryResult`` with chunks, formatted context, and source references.
        When the store is empty or no chunks pass the threshold, ``chunks``
        is empty and ``context`` is an empty string.
    """
    settings = settings or get_settings()
    store = store or get_vector_store(settings)

    chunks: list[RetrievedChunk] = retrieve(
        query=question,
        settings=settings,
        store=store,
        top_k=top_k,
        threshold=threshold,
    )

    context = build_context(chunks, max_chars=max_context_chars)
    sources = build_source_references(chunks)

    return QueryResult(
        question=question,
        chunks=chunks,
        context=context,
        sources=sources,
    )
