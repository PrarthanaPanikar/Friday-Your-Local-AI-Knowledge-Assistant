"""Stage C â€” document chunking.

Splits cleaned LangChain Documents into smaller, overlapping chunks suitable
for embedding and vector-store indexing.

What this module does
---------------------
* Uses ``RecursiveCharacterTextSplitter`` with the separators, chunk size and
  overlap drawn from ``Settings`` (all overrideable via ``RAG_*`` env vars).
* Copies all source metadata from the parent document into every child chunk.
* Adds three extra metadata fields to every chunk:

  ``chunk_index``  â€” 0-based position of this chunk within its source document.
  ``chunk_id``     â€” Stable string identifier:
                     ``<source>::p<page>::c<chunk_index>`` for PDFs,
                     ``<source>::c<chunk_index>`` for other file types.
                     This ID is used as the ChromaDB document ID so that
                     re-indexing a file replaces its old chunks rather than
                     creating duplicates.
  ``chunk_total``  â€” Total number of chunks produced from the same document.

What it deliberately does NOT do
---------------------------------
* It does not embed text â€” that is Stage D.
* It does not write to the vector store â€” that is Stage E.

Public API
----------
``chunk_document(doc, settings) -> list[Document]``
``chunk_documents(docs, settings) -> list[Document]``
"""

from __future__ import annotations

import logging
from copy import deepcopy

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _make_chunk_id(source: str, page: int | None, chunk_index: int) -> str:
    """Build a stable, unique ID for a single chunk.

    Format:
      ``data/pdf/paper.pdf::p3::c0``   (PDF, page 3, first chunk)
      ``data/text_files/ml.txt::c2``   (text file, third chunk)
    """
    if page is not None:
        return f"{source}::p{page}::c{chunk_index}"
    return f"{source}::c{chunk_index}"


def _make_splitter(settings: Settings) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=list(settings.separators),
        length_function=len,
        is_separator_regex=False,
    )


def chunk_document(
    doc: Document,
    settings: Settings | None = None,
) -> list[Document]:
    """Split one Document into chunks, returning a list of new Documents.

    Returns an empty list if ``doc.page_content`` is blank.
    Each returned Document carries all metadata from *doc* plus the three
    chunk-specific fields described in the module docstring.
    """
    settings = settings or get_settings()

    if not doc.page_content.strip():
        return []

    splitter = _make_splitter(settings)
    raw_chunks: list[str] = splitter.split_text(doc.page_content)

    # Filter out chunks that are purely whitespace after splitting.
    texts = [t for t in raw_chunks if t.strip()]

    if not texts:
        return []

    source: str = doc.metadata.get("source", "unknown")
    page: int | None = doc.metadata.get("page")  # present for PDFs only

    total = len(texts)
    chunks: list[Document] = []
    for idx, text in enumerate(texts):
        metadata = deepcopy(doc.metadata)
        metadata["chunk_index"] = idx
        metadata["chunk_total"] = total
        metadata["chunk_id"] = _make_chunk_id(source, page, idx)
        chunks.append(Document(page_content=text, metadata=metadata))

    return chunks


def chunk_documents(
    docs: list[Document],
    settings: Settings | None = None,
) -> list[Document]:
    """Chunk every document in *docs* and return the flat list of all chunks."""
    settings = settings or get_settings()
    result: list[Document] = []
    for doc in docs:
        chunks = chunk_document(doc, settings)
        result.extend(chunks)
    logger.debug(
        "Chunking produced %d chunks from %d documents.", len(result), len(docs)
    )
    return result
