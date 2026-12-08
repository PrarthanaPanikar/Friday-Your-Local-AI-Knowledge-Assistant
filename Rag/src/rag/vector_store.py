"""Stage E â€” ChromaDB persistent vector store.

Wraps a single ChromaDB collection backed by ``Settings.vector_store_dir``.
The collection uses cosine distance (``hnsw:space=cosine``) throughout.

Distance semantics (verified on ChromaDB 1.5.9)
------------------------------------------------
ChromaDB's cosine space stores:

    distance = 1 âˆ’ cosine_similarity      (range 0 â€¦ 2)

Where:
  distance 0.0  â†’  cosine_sim 1.0   (identical vectors)
  distance 1.0  â†’  cosine_sim 0.0   (orthogonal, unrelated)
  distance 2.0  â†’  cosine_sim âˆ’1.0  (opposite)

**Retrieval threshold** is therefore a *distance* upper-bound: keep chunks
where ``distance < threshold``.  A threshold of 0.7 means cosine_sim > 0.3
(moderate relevance).  This is enforced in ``retrieval.py``, not here.

What this module does
---------------------
* ``ChromaVectorStore`` â€” the main class.
  - ``upsert_chunks(chunks, embeddings)``  â€” add or replace chunks by chunk_id.
  - ``query(embedding, n_results)``        â€” raw similarity search.
  - ``delete_by_source(source)``           â€” remove all chunks for one file.
  - ``get_collection_info()``              â€” count and name.
  - ``reset()``                            â€” delete and recreate the collection.
* ``get_vector_store(settings)``           â€” module-level cached accessor.

What it deliberately does NOT do
---------------------------------
* It does not generate embeddings â€” that is Stage D.
* It does not apply the similarity threshold â€” that is Stage F (retrieval).
* It does not store raw document text from the ingestion manifest â€” the
  ``documents`` field in ChromaDB holds the chunk text, which is enough for
  context assembly.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

import chromadb
from langchain_core.documents import Document

from rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Metadata key that holds the HNSW distance space setting.
_COSINE_METADATA = {"hnsw:space": "cosine"}

# Module-level cache: one store per (vector_store_dir, collection_name) pair.
_STORE_CACHE: dict[tuple[str, str], "ChromaVectorStore"] = {}
_STORE_LOCK = threading.Lock()


@dataclass
class QueryResult:
    """One row returned by ``ChromaVectorStore.query``."""

    chunk_id: str
    text: str
    distance: float          # cosine distance, range [0, 2]; lower = more similar
    metadata: dict[str, Any]


class ChromaVectorStore:
    """Thin wrapper around a persistent ChromaDB collection.

    Parameters
    ----------
    settings:
        Pipeline settings.  ``vector_store_dir`` and ``collection_name`` are
        read from here.
    client:
        Optional pre-built ChromaDB client.  Pass an ``EphemeralClient`` in
        tests to avoid touching the filesystem.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        client: chromadb.ClientAPI | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        if client is not None:
            self._client = client
        else:
            self._settings.ensure_directories()
            self._client = chromadb.PersistentClient(
                path=str(self._settings.vector_store_dir)
            )
        self._collection = self._get_or_create_collection()

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _get_or_create_collection(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=self._settings.collection_name,
            metadata=_COSINE_METADATA,
        )

    # ------------------------------------------------------------------ #
    # Public write API
    # ------------------------------------------------------------------ #

    def upsert_chunks(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
    ) -> None:
        """Add or replace chunks in the collection.

        Uses the ``chunk_id`` metadata field as the ChromaDB document ID.
        If a chunk with the same ID already exists it is overwritten, so
        re-indexing a file replaces its old content without creating
        duplicates.

        Args:
            chunks:     Chunked Documents (from Stage C).  Each must have
                        ``chunk_id`` in its metadata.
            embeddings: One float vector per chunk (from Stage D).

        Raises:
            ValueError: If ``len(chunks) != len(embeddings)`` or if any
                        chunk is missing ``chunk_id``.
        """
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length"
            )

        ids: list[str] = []
        texts: list[str] = []
        metas: list[dict[str, Any]] = []

        for chunk in chunks:
            chunk_id = chunk.metadata.get("chunk_id")
            if not chunk_id:
                raise ValueError(
                    f"Chunk is missing 'chunk_id' metadata: {chunk.metadata}"
                )
            ids.append(str(chunk_id))
            texts.append(chunk.page_content)
            # ChromaDB requires all metadata values to be str/int/float/bool.
            # ingestion._clean_metadata already enforced this, but we do a
            # defensive pass here because chunks can come from other sources.
            metas.append(_sanitise_metadata(chunk.metadata))

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metas,
        )
        logger.debug("Upserted %d chunk(s) into '%s'.", len(ids), self._settings.collection_name)

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks whose metadata ``source`` field equals *source*.

        Returns the number of chunks deleted.  Returns 0 if no chunks matched
        or if the collection is empty.

        Args:
            source: The relative-posix-path source string stored in metadata
                    (e.g. ``"data/pdf/paper.pdf"``).
        """
        try:
            # ChromaDB where-filter on metadata field.
            existing = self._collection.get(
                where={"source": source},
                include=[],  # we only need IDs
            )
            ids = existing.get("ids", [])
            if ids:
                self._collection.delete(ids=ids)
                logger.info(
                    "Deleted %d chunk(s) for source '%s'.", len(ids), source
                )
            return len(ids)
        except Exception as exc:  # pragma: no cover
            logger.warning(
                "Could not delete chunks for source '%s': %s", source, exc
            )
            return 0

    def reset(self) -> None:
        """Delete and recreate the collection, removing all stored vectors.

        Intended for tests and re-indexing workflows that need a clean slate.
        """
        try:
            self._client.delete_collection(self._settings.collection_name)
        except Exception:
            pass  # collection may not exist yet
        self._collection = self._get_or_create_collection()
        logger.info("Collection '%s' reset.", self._settings.collection_name)

    # ------------------------------------------------------------------ #
    # Public read API
    # ------------------------------------------------------------------ #

    def query(
        self,
        embedding: list[float],
        n_results: int,
    ) -> list[QueryResult]:
        """Return the *n_results* nearest chunks to *embedding*.

        Returns an empty list when the collection is empty or has fewer
        documents than *n_results* (ChromaDB raises in that case â€” we
        handle it gracefully).

        Args:
            embedding:  Query vector (same dimensionality as stored vectors).
            n_results:  Maximum number of results to return.

        Returns:
            List of ``QueryResult`` sorted by ascending distance (most
            similar first).
        """
        count = self._collection.count()
        if count == 0:
            return []

        # ChromaDB raises if n_results > collection size.
        actual_n = min(n_results, count)

        try:
            raw = self._collection.query(
                query_embeddings=[embedding],
                n_results=actual_n,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.warning("ChromaDB query failed: %s", exc)
            return []

        results: list[QueryResult] = []
        for chunk_id, text, meta, dist in zip(
            raw["ids"][0],
            raw["documents"][0],
            raw["metadatas"][0],
            raw["distances"][0],
        ):
            results.append(
                QueryResult(
                    chunk_id=chunk_id,
                    text=text or "",
                    distance=float(dist),
                    metadata=meta or {},
                )
            )
        return results

    def get_collection_info(self) -> dict[str, Any]:
        """Return basic metadata about the collection."""
        return {
            "name": self._settings.collection_name,
            "count": self._collection.count(),
            "vector_store_dir": str(self._settings.vector_store_dir),
        }


# ------------------------------------------------------------------ #
# Module-level cache (one store per (dir, collection) pair)
# ------------------------------------------------------------------ #

def get_vector_store(settings: Settings | None = None) -> ChromaVectorStore:
    """Return a cached ``ChromaVectorStore`` for the given settings.

    Creates a new persistent store on first call.  Subsequent calls with the
    same ``(vector_store_dir, collection_name)`` return the same object.
    Pass a fresh ``Settings`` with a different ``vector_store_dir`` to get an
    isolated store (useful in tests).
    """
    settings = settings or get_settings()
    key = (str(settings.vector_store_dir), settings.collection_name)
    with _STORE_LOCK:
        if key not in _STORE_CACHE:
            _STORE_CACHE[key] = ChromaVectorStore(settings)
        return _STORE_CACHE[key]


def clear_store_cache() -> None:
    """Evict all cached vector stores.

    Intended for tests only.
    """
    with _STORE_LOCK:
        _STORE_CACHE.clear()


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _sanitise_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Ensure all metadata values are ChromaDB-safe (str/int/float/bool).

    ``None`` values and empty strings are dropped.  Anything that is not
    already a scalar is stringified.  This mirrors ``ingestion._clean_metadata``
    but is applied defensively here as well.
    """
    out: dict[str, Any] = {}
    for k, v in metadata.items():
        if v is None:
            continue
        if isinstance(v, str):
            v = v.strip()
            if not v:
                continue
        elif not isinstance(v, (int, float, bool)):
            v = str(v)
        out[k] = v
    return out
