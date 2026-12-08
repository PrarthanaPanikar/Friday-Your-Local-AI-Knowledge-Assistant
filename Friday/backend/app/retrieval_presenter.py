"""Phase 7A: Retrieval transparency presenter.

Builds RetrievalDetailsOut from QueryResult.chunks, grouping by source
and calculating source share and chunk ranks.
"""

from __future__ import annotations

from typing import Any

from app.schemas.chat import RetrievalDetailsOut, RetrievedChunkOut, SourceDetailOut


def build_retrieval_details(
    chunks: list[Any],  # list[RetrievedChunk]
) -> RetrievalDetailsOut:
    """Build retrieval transparency details from retrieved chunks.

    Args:
        chunks: List of RetrievedChunk objects from query_pipeline().chunks.

    Returns:
        RetrievalDetailsOut with chunk-level details and source-level summary.
    """
    if not chunks:
        return RetrievalDetailsOut(
            retrieved_chunk_count=0,
            chunks=[],
            sources=[],
        )

    # Build chunk-level details (preserve rank order).
    chunk_outs: list[RetrievedChunkOut] = []
    for rank, chunk in enumerate(chunks, start=1):
        chunk_outs.append(
            RetrievedChunkOut(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                rank=rank,
                source=chunk.source,
                file_name=chunk.file_name,
                file_type=chunk.file_type,
                page=chunk.page,
                distance=round(chunk.distance, 6),  # Store as-is; use 6 decimals
                similarity=round(chunk.similarity, 6),  # Already 1 - distance
            )
        )

    # Group by source for source-level summary.
    source_map: dict[str, dict[str, Any]] = {}
    source_order: list[str] = []

    for chunk in chunks:
        src = chunk.source
        if src not in source_map:
            source_map[src] = {
                "file_name": chunk.file_name,
                "file_type": chunk.file_type,
                "pages": set(),
                "chunk_ids": [],
                "count": 0,
            }
            source_order.append(src)
        source_map[src]["count"] += 1
        source_map[src]["chunk_ids"].append(chunk.chunk_id)
        if chunk.page is not None:
            source_map[src]["pages"].add(chunk.page)

    # Build source-level details with share calculation.
    total_chunks = len(chunks)
    source_outs: list[SourceDetailOut] = []

    for src in source_order:
        info = source_map[src]
        source_share = (info["count"] / total_chunks * 100.0) if total_chunks > 0 else 0.0

        source_outs.append(
            SourceDetailOut(
                file_name=info["file_name"],
                file_type=info["file_type"],
                pages=sorted(info["pages"]),
                retrieved_chunk_count=info["count"],
                source_share=round(source_share, 2),
                chunk_ids=info["chunk_ids"],
            )
        )

    return RetrievalDetailsOut(
        retrieved_chunk_count=total_chunks,
        chunks=chunk_outs,
        sources=source_outs,
    )
