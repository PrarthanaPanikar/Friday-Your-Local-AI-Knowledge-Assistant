"""Stage D â€” local text embeddings.

Loads ``sentence-transformers/all-MiniLM-L6-v2`` (or whichever model is
configured via ``RAG_EMBEDDING_MODEL``) exactly once per process and caches
the loaded model at module level.  Every subsequent call reuses the same
in-memory model, so there is no overhead from repeated disk I/O or model
initialisation.

What this module does
---------------------
* Provides ``get_model() -> SentenceTransformer`` â€” load-once accessor.
* Provides ``embed_texts(texts, settings) -> list[list[float]]`` â€” the main
  entry point for generating embeddings.
* Respects ``Settings.embedding_batch_size`` for memory-efficient batching.
* Returns 384-dimensional float vectors for ``all-MiniLM-L6-v2``.

What it deliberately does NOT do
---------------------------------
* It does not persist embeddings â€” that is Stage E (ChromaDB).
* It does not fall back to a cloud API when the local model is unavailable.

Thread safety
-------------
``SentenceTransformer.encode()`` is not documented as thread-safe; callers
that use thread pools (e.g. FastAPI background tasks) should acquire the lock
exposed as ``MODEL_LOCK`` before calling ``embed_texts``.  Within the RAG
pipeline itself (single-threaded use) the lock is a no-op overhead.
"""

from __future__ import annotations

import logging
import threading

from sentence_transformers import SentenceTransformer

from rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

# Module-level cache: keyed by model name so that tests which override
# RAG_EMBEDDING_MODEL still benefit from caching within a single test run.
_MODEL_CACHE: dict[str, SentenceTransformer] = {}
_CACHE_LOCK = threading.Lock()

# Public lock that callers (e.g. the FastAPI thread pool) can acquire when
# they need exclusive access to the embedding model.
MODEL_LOCK = threading.Lock()


def get_model(settings: Settings | None = None) -> SentenceTransformer:
    """Return the cached SentenceTransformer, loading it on first call.

    The model is cached by its name, so changing ``RAG_EMBEDDING_MODEL`` in
    a new ``Settings`` instance loads a different (also cached) model.
    """
    settings = settings or get_settings()
    name = settings.embedding_model_name

    with _CACHE_LOCK:
        if name not in _MODEL_CACHE:
            logger.info("Loading embedding model '%s' (first use)â€¦", name)
            _MODEL_CACHE[name] = SentenceTransformer(name)
            logger.info("Embedding model '%s' ready.", name)
        return _MODEL_CACHE[name]


def embed_texts(
    texts: list[str],
    settings: Settings | None = None,
) -> list[list[float]]:
    """Embed a list of strings and return one float vector per string.

    Returns an empty list when *texts* is empty.  Vectors are normalised
    (unit-length) which is what cosine-similarity search expects.

    Args:
        texts:    Non-empty strings to embed.  Empty strings are allowed but
                  will produce a near-zero vector â€” callers should filter them
                  out before calling this function.
        settings: Pipeline settings; uses ``get_settings()`` when omitted.

    Returns:
        A list of float lists, one per input string, each of length
        ``model.get_sentence_embedding_dimension()``.
    """
    if not texts:
        return []

    settings = settings or get_settings()
    model: SentenceTransformer = get_model(settings)
    batch_size = settings.embedding_batch_size

    logger.debug("Embedding %d text(s) in batches of %d.", len(texts), batch_size)

    # encode() returns a numpy ndarray; convert to plain Python lists so
    # ChromaDB and tests have no numpy dependency.
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,  # unit vectors for cosine similarity
        show_progress_bar=False,
    )
    return [v.tolist() for v in vectors]


def clear_cache() -> None:
    """Remove all cached models.

    Intended for tests that need a clean state between test cases.
    Not needed in production â€” the cache lives for the process lifetime.
    """
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()
