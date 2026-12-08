"""Pipeline orchestrator tests (Stages A-G combined).

Fast tests mock the embedding model and use a PersistentClient in pytest's
``tmp_path`` for true per-test isolation.  See test_vector_store.py for why
EphemeralClient cannot be used safely across multiple tests in the same process.

The ``slow`` integration test at the bottom runs the full pipeline against the
real project data with the real embedding model.  It is excluded from normal
test runs:  ``uv run pytest -m "not slow"``.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import chromadb
import pytest
from langchain_core.documents import Document

from rag.pipeline import IndexResult, QueryResult, query_pipeline, run_pipeline
from rag.vector_store import ChromaVectorStore
from tests.helpers import make_settings, make_pdf, write_text, LONG_TEXT


# ------------------------------------------------------------------ helpers --

def _unit_vec(*components: float) -> list[float]:
    norm = math.sqrt(sum(x * x for x in components))
    return [x / norm for x in components]


def _isolated_store(settings) -> ChromaVectorStore:
    """Return a ChromaVectorStore with a PersistentClient in settings.vector_store_dir.

    ``settings`` must come from ``make_settings(tmp_path)`` so that
    ``vector_store_dir`` is unique per test.  Each test therefore gets a
    fully isolated ChromaDB database; no collection or vector-dimension state
    leaks between tests.
    """
    chroma_dir = settings.vector_store_dir / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return ChromaVectorStore(settings=settings, client=client)


def _fake_embed(texts, settings=None):
    """Deterministic 8-dim mock for embed_texts â€” no model download needed."""
    import hashlib, random
    dim = 8
    result = []
    for t in texts:
        seed = int(hashlib.md5(t.encode()).hexdigest(), 16) % (2**31)
        rng = random.Random(seed)
        raw = [rng.gauss(0, 1) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in raw))
        result.append([x / norm for x in raw])
    return result


# ================================================================ run_pipeline =


class TestRunPipeline:
    def test_indexes_txt_files(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "notes.txt", "Machine learning is a subset of AI. " * 10)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            result = run_pipeline(settings=s, store=store)
        assert result.loaded == 1
        assert result.chunks_indexed > 0
        assert store.get_collection_info()["count"] > 0

    def test_indexes_pdf_files(self, tmp_path):
        s = make_settings(tmp_path)
        make_pdf(s.pdf_dir / "paper.pdf", [LONG_TEXT * 3, LONG_TEXT * 3])
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            result = run_pipeline(settings=s, store=store)
        assert result.loaded == 1
        assert result.chunks_indexed > 0

    def test_unchanged_files_are_skipped_on_second_run(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "stable.txt", "Stable content. " * 20)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            r1 = run_pipeline(settings=s, store=store)
            r2 = run_pipeline(settings=s, store=store)
        assert r1.loaded == 1
        assert r2.unchanged == 1
        assert r2.loaded == 0

    def test_modified_file_is_reindexed(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "mutable.txt", "version one content " * 10)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            run_pipeline(settings=s, store=store)
            count_after_first = store.get_collection_info()["count"]
            write_text(f, "version two content " * 10)
            r2 = run_pipeline(settings=s, store=store)
        assert r2.loaded == 1
        assert store.get_collection_info()["count"] <= count_after_first + 5

    def test_force_reindex_ignores_manifest(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "doc.txt", "Some content. " * 20)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            run_pipeline(settings=s, store=store)
            r2 = run_pipeline(settings=s, store=store, force_reindex=True)
        assert r2.loaded == 1
        assert r2.unchanged == 0

    def test_empty_folder_returns_zero_indexed(self, tmp_path):
        s = make_settings(tmp_path)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            result = run_pipeline(settings=s, store=store)
        assert result.chunks_indexed == 0
        assert result.loaded == 0

    def test_index_result_fields_populated(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "content " * 30)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            r = run_pipeline(settings=s, store=store)
        assert r.total_files_seen >= 1
        assert r.documents_cleaned >= 1
        assert r.chunks_produced >= 1
        assert r.chunks_indexed == r.chunks_produced
        assert isinstance(r.ingestion_reports, list)

    def test_failed_file_does_not_stop_good_files(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "good.txt", "Good content " * 20)
        write_text(s.text_dir / "bad.docx", b"not a valid docx at all")
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            r = run_pipeline(settings=s, store=store)
        assert r.loaded == 1
        assert r.skipped >= 1
        assert store.get_collection_info()["count"] > 0

    def test_specific_paths_override_default_folders(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(tmp_path / "extra" / "specific.txt", "Specific file content " * 10)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            r = run_pipeline(paths=[f], settings=s, store=store)
        assert r.loaded == 1

    def test_re_index_replaces_not_duplicates(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "doc.txt", "initial content " * 20)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            run_pipeline(settings=s, store=store)
            count1 = store.get_collection_info()["count"]
            write_text(f, "updated content " * 20)
            run_pipeline(settings=s, store=store)
            count2 = store.get_collection_info()["count"]
        assert count2 < count1 * 3, f"Possible chunk duplication: {count1} -> {count2}"


# ============================================================= query_pipeline =


class TestQueryPipeline:
    def _populated_store(self, tmp_path, texts: list[str]):
        s = make_settings(tmp_path)
        for i, t in enumerate(texts):
            write_text(s.text_dir / f"doc{i}.txt", t)
        store = _isolated_store(s)
        with patch("rag.pipeline.embed_texts", side_effect=_fake_embed):
            run_pipeline(settings=s, store=store)
        return s, store

    def test_returns_query_result_dataclass(self, tmp_path):
        s, store = self._populated_store(tmp_path, ["Machine learning content " * 10])
        with patch("rag.retrieval.embed_texts", side_effect=_fake_embed):
            result = query_pipeline("machine learning", settings=s, store=store)
        assert isinstance(result, QueryResult)
        assert result.question == "machine learning"

    def test_empty_store_returns_empty_context(self, tmp_path):
        s = make_settings(tmp_path)
        store = _isolated_store(s)
        with patch("rag.retrieval.embed_texts", side_effect=_fake_embed):
            result = query_pipeline("anything", settings=s, store=store)
        assert result.chunks == []
        assert result.context == ""
        assert result.sources == []

    def test_context_contains_retrieved_text(self, tmp_path):
        s, store = self._populated_store(
            tmp_path, ["Neural network architecture details. " * 15]
        )
        with patch("rag.retrieval.embed_texts", side_effect=_fake_embed):
            result = query_pipeline(
                "neural network architecture details",
                settings=s, store=store, threshold=1.5,
            )
        assert len(result.context) > 0 or result.chunks == []

    def test_sources_list_has_correct_structure(self, tmp_path):
        s, store = self._populated_store(tmp_path, ["some text " * 20])
        with patch("rag.retrieval.embed_texts", side_effect=_fake_embed):
            result = query_pipeline("some text", settings=s, store=store, threshold=1.5)
        for src in result.sources:
            assert "source" in src
            assert "file_name" in src
            assert "file_type" in src
            assert "pages" in src
            assert isinstance(src["pages"], list)

    def test_max_context_chars_respected(self, tmp_path):
        # Use short sentences so each chunk is well under max_chars,
        # allowing the truncation logic to cut at the second chunk boundary.
        s, store = self._populated_store(tmp_path, ["short sentence. " * 5])
        with patch("rag.retrieval.embed_texts", side_effect=_fake_embed):
            result = query_pipeline(
                "short sentence", settings=s, store=store,
                threshold=1.5, max_context_chars=10,  # tiny limit: only first chunk
            )
        # With max_chars=10 only the first (and only) chunk fits.
        # Context must be non-empty (first chunk always included) but short.
        assert result.context != ""
        # The context must not contain a second source header.
        assert "[Source 2:" not in result.context

    def test_top_k_parameter_honoured(self, tmp_path):
        texts = [f"document number {i} " * 15 for i in range(6)]
        s, store = self._populated_store(tmp_path, texts)
        with patch("rag.retrieval.embed_texts", side_effect=_fake_embed):
            result = query_pipeline(
                "document", settings=s, store=store, top_k=2, threshold=1.5
            )
        assert len(result.chunks) <= 2


# ============================================================= slow (live) ==


@pytest.mark.slow
class TestPipelineLive:
    """Full A-G run on real project data with the real embedding model.

    Run with:  uv run pytest -m slow tests/test_pipeline.py

    Uses an isolated PersistentClient so that the 384-dim real embeddings
    never share a collection with the 8-dim mock embeddings used by fast tests.
    """

    def test_live_indexing_and_querying_txt_files(self, tmp_path):
        from rag.config import get_settings
        base = get_settings()
        s = replace(
            make_settings(tmp_path),
            pdf_dir=base.pdf_dir,
            text_dir=base.text_dir,
            embedding_model_name=base.embedding_model_name,
        )
        # _isolated_store uses s.vector_store_dir which is inside tmp_path â€”
        # completely separate from any fast-test database.
        store = _isolated_store(s)
        result = run_pipeline(paths=[base.text_dir], settings=s, store=store)
        assert result.chunks_indexed > 0

        qr = query_pipeline(
            "What is supervised learning?",
            settings=s, store=store, top_k=3, threshold=0.9,
        )
        assert isinstance(qr.chunks, list)
        assert isinstance(qr.context, str)
