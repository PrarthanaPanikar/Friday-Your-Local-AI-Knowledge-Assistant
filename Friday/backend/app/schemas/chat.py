"""Chat API schemas â€” Pydantic request/response models.

Validation rules:
  - question: stripped, non-empty, at most MAX_QUESTION_LENGTH chars.
  - sources: list of SourceOut dicts (file_name, file_type, pages).

Phase 7A: Extended schemas include retrieval transparency
  - RetrievedChunkOut: individual chunk with metadata, distance, similarity
  - SourceDetailOut: source-level aggregation with chunk count and share
  - ChatResponse: added retrieval_details with chunks and source-level summary
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

# Hard limit on question length â€” protects the model's context window and
# gives a clean 422 instead of a confusing retrieval failure.
MAX_QUESTION_LENGTH = 2000


class ChatRequest(BaseModel):
    """POST /api/chat request body."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="The user's question.",
        examples=["What is supervised learning?"],
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only questions after stripping."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty or whitespace-only")
        return stripped


class SourceOut(BaseModel):
    """One source document reference (backward-compatible summary)."""

    file_name: str = Field(..., description="Name of the source file.")
    file_type: str = Field(..., description="File extension, e.g. 'pdf'.")
    pages: list[int] = Field(
        default_factory=list,
        description="Pages the content was retrieved from (PDFs only).",
    )


class RetrievedChunkOut(BaseModel):
    """One retrieved chunk with full retrieval metadata.

    Phase 7A: Transparency for source attribution and verification.
    """

    chunk_id: str = Field(
        ...,
        description="Stable chunk identifier (e.g., 'source/file.pdf::p1::c0').",
    )
    text: str = Field(..., description="The chunk text.")
    rank: int = Field(
        ...,
        ge=1,
        description="Retrieval rank (1 = most similar, n = nth most similar).",
    )
    source: str = Field(..., description="Relative posix path of the source file.")
    file_name: str = Field(..., description="Basename of the source file.")
    file_type: str = Field(..., description="File extension without dot (pdf, txt, etc).")
    page: int | None = Field(
        None,
        description="1-based page number for PDFs; None for other types.",
    )
    distance: float = Field(
        ...,
        description="Cosine distance from query (range 0â€“2; lower = more similar).",
    )
    similarity: float = Field(
        ...,
        description="Cosine similarity (1 âˆ’ distance; range âˆ’1 to 1). Indicates relevance, not answer correctness.",
    )


class SourceDetailOut(BaseModel):
    """Source-level retrieval summary for one document.

    Phase 7A: Shows which sources were retrieved and how many chunks from each.
    """

    file_name: str = Field(..., description="Basename of the source file.")
    file_type: str = Field(..., description="File extension without dot.")
    pages: list[int] = Field(
        default_factory=list,
        description="Page numbers chunks were retrieved from (PDFs only).",
    )
    retrieved_chunk_count: int = Field(
        ...,
        ge=0,
        description="Number of chunks retrieved from this source.",
    )
    source_share: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Percentage of total retrieved chunks from this source.",
    )
    chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk IDs retrieved from this source.",
    )


class RetrievalDetailsOut(BaseModel):
    """Retrieval transparency: which chunks were provided to the LLM.

    Phase 7A: Tracks the exact retrieval process for explainability.
    """

    retrieved_chunk_count: int = Field(
        ...,
        ge=0,
        description="Total number of chunks retrieved and provided to the LLM.",
    )
    chunks: list[RetrievedChunkOut] = Field(
        default_factory=list,
        description="Retrieved chunks in rank order (best-first), with metadata.",
    )
    sources: list[SourceDetailOut] = Field(
        default_factory=list,
        description="Per-source retrieval summary (deduplicated by source file).",
    )


class ChatResponse(BaseModel):
    """POST /api/chat response body."""

    answer: str = Field(..., description="The generated grounded answer.")
    sources: list[SourceOut] = Field(
        default_factory=list,
        description="Source references the answer was grounded in (backward-compatible).",
    )
    model: str = Field(..., description="The Ollama model that answered.")
    retrieval_details: RetrievalDetailsOut | None = Field(
        None,
        description="Phase 7A: Retrieved chunks and source-level retrieval summary.",
    )


class HealthResponse(BaseModel):
    """GET /health response body."""

    status: str = Field(..., description="'ok' or 'degraded'.")
    ollama: dict = Field(
        ...,
        description="Ollama availability: available, model_ready, models.",
    )
    rag: dict = Field(
        ...,
        description="RAG index status: available, indexed_sources.",
    )
