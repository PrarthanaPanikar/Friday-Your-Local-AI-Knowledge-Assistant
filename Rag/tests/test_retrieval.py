"""Stages F and G tests: retrieval and context preparation.

All tests use mocked embeddings and a PersistentClient in pytest's ``tmp_path``
for true per-test isolation.  See test_vector_store.py for why EphemeralClient
cannot be used safely across multiple tests in the same process.
"""

from __future__ import annotations

import math
from dataclasses import replace
from unittest.mock import patch

import chromadb
import pytest
from langchain_core.documents import Document

from rag.retrieval import (
    RetrievedChunk,
    build_context,
    build_source_references,
    retrieve,
)
from rag.vector_store import ChromaVectorStore
from tests.helpers import make_settings


# ------------------------------------------------------------------ helpers --

def _unit_vec(*components: float) -> list[float]:
    norm = math.sqrt(sum(x * x for x in components))
    return [x / norm for x in components]


def _chunk_doc(text: str, source: str, chunk_index: int = 0,
               page: int | None = None) -> Document:
    meta = {
        "source": source,
        "file_name": source.split("/")[-1],
        "file_type": source.rsplit(".", 1)[-1],
        "chunk_index": chunk_index,
        "chunk_total": 1,
        "chunk_id": (
            f"{source}::p{page}::c{chunk_index}"
            if page is not None
            else f"{source}::c{chunk_index}"
        ),
    }
    if page is not None:
        meta["page"] = page
    return Document(page_content=text, metadata=meta)


def _store_with_chunks(tmp_path, chunks, embeddings,
                       collection_name: str = "test-retrieval") -> ChromaVectorStore:
    s = replace(make_settings(tmp_path), collection_name=collection_name)
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    store = ChromaVectorStore(settings=s, client=client)
    if chunks:
        store.upsert_chunks(chunks, embeddings)
    return store


def _mock_embed(query_text: str, return_vec: list[float]):
    """Context manager that patches embed_texts to return return_vec for any input."""
    return patch(
        "rag.retrieval.embed_texts",
        return_value=[return_vec],
    )


# ================================================================ retrieve ==


class TestRetrieve:
    def test_returns_empty_list_for_empty_store(self, tmp_path):
        store = _store_with_chunks(tmp_path, [], [], "empty")
        s = make_settings(tmp_path)
        query_vec = _unit_vec(1.0, 0.0)
        with _mock_embed("anything", query_vec):
            results = retrieve("anything", settings=s, store=store)
        assert results == []

    def test_returns_empty_list_for_blank_query(self, tmp_path):
        store = _store_with_chunks(tmp_path, [], [], "blank")
        s = make_settings(tmp_path)
        with _mock_embed("", _unit_vec(1.0, 0.0)):
            results = retrieve("   ", settings=s, store=store)
        assert results == []

    def test_returns_most_similar_chunk_first(self, tmp_path):
        v_query = _unit_vec(1.0, 0.0)
        v_close = _unit_vec(1.0, 0.0)   # distance â‰ˆ 0 (identical)
        v_far = _unit_vec(0.0, 1.0)     # distance = 1 (orthogonal)
        chunks = [
            _chunk_doc("close doc", "data/text_files/close.txt"),
            _chunk_doc("far doc", "data/text_files/far.txt"),
        ]
        store = _store_with_chunks(tmp_path, chunks, [v_close, v_far], "order")
        s = make_settings(tmp_path)
        with _mock_embed("query", v_query):
            results = retrieve("query", settings=s, store=store, threshold=1.5)
        assert results[0].text == "close doc"
        assert results[1].text == "far doc"

    def test_threshold_filters_out_distant_chunks(self, tmp_path):
        """Chunks with distance >= threshold must be excluded."""
        v_query = _unit_vec(1.0, 0.0)
        v_close = _unit_vec(1.0, 0.0)   # distance â‰ˆ 0
        v_far = _unit_vec(0.0, 1.0)     # distance = 1
        chunks = [
            _chunk_doc("close", "data/text_files/close.txt"),
            _chunk_doc("far", "data/text_files/far.txt"),
        ]
        store = _store_with_chunks(tmp_path, chunks, [v_close, v_far], "threshold-filter")
        s = make_settings(tmp_path)
        # Threshold 0.5: distance < 0.5 required; close (distâ‰ˆ0) passes, far (dist=1) excluded.
        with _mock_embed("query", v_query):
            results = retrieve("query", settings=s, store=store, threshold=0.5)
        assert len(results) == 1
        assert results[0].text == "close"

    def test_threshold_zero_returns_nothing(self, tmp_path):
        """threshold=0 means distance must be < 0, which nothing satisfies."""
        v = _unit_vec(1.0, 0.0)
        chunks = [_chunk_doc("some text", "data/text_files/f.txt")]
        store = _store_with_chunks(tmp_path, chunks, [v], "thresh-zero")
        s = make_settings(tmp_path)
        with _mock_embed("query", v):
            results = retrieve("query", settings=s, store=store, threshold=0.0)
        assert results == []

    def test_threshold_two_includes_all_chunks(self, tmp_path):
        """threshold=2.0 is the maximum cosine distance; to include an opposite
        vector (distance=2.0 exactly) the threshold must be > 2.0.  This test
        uses a threshold of 2.1 (above the theoretical maximum) to verify that
        nothing is filtered out when the threshold is effectively unbounded."""
        v_query = _unit_vec(1.0, 0.0)
        v_opposite = _unit_vec(-1.0, 0.0)  # distance = 2.0 exactly
        chunks = [_chunk_doc("opposite chunk", "data/text_files/opp.txt")]
        store = _store_with_chunks(tmp_path, chunks, [v_opposite], "thresh-two")
        s = make_settings(tmp_path)
        with _mock_embed("query", v_query):
            results = retrieve("query", settings=s, store=store, threshold=2.1)
        assert len(results) == 1

    def test_top_k_limits_results(self, tmp_path):
        v = _unit_vec(1.0, 0.0)
        chunks = [
            _chunk_doc(f"doc {i}", f"data/text_files/f{i}.txt", chunk_index=0)
            for i in range(10)
        ]
        store = _store_with_chunks(tmp_path, chunks, [v] * 10, "top-k")
        s = make_settings(tmp_path)
        with _mock_embed("query", v):
            results = retrieve("query", settings=s, store=store, top_k=3, threshold=1.5)
        assert len(results) <= 3

    def test_retrieved_chunk_fields_populated(self, tmp_path):
        v = _unit_vec(1.0, 0.0)
        chunk = _chunk_doc("test text", "data/pdf/paper.pdf", page=5, chunk_index=2)
        store = _store_with_chunks(tmp_path, [chunk], [v], "fields")
        s = make_settings(tmp_path)
        with _mock_embed("query", v):
            results = retrieve("query", settings=s, store=store, threshold=1.5)
        assert len(results) == 1
        rc = results[0]
        assert rc.text == "test text"
        assert rc.source == "data/pdf/paper.pdf"
        assert rc.file_name == "paper.pdf"
        assert rc.file_type == "pdf"
        assert rc.page == 5
        assert rc.chunk_index == 2
        assert rc.distance == pytest.approx(0.0, abs=1e-5)
        assert rc.similarity == pytest.approx(1.0, abs=1e-5)

    def test_similarity_equals_one_minus_distance(self, tmp_path):
        v_query = _unit_vec(1.0, 0.0)
        v_stored = _unit_vec(0.6, 0.8)  # not identical
        chunk = _chunk_doc("partial", "data/text_files/partial.txt")
        store = _store_with_chunks(tmp_path, [chunk], [v_stored], "sim-dist")
        s = make_settings(tmp_path)
        with _mock_embed("q", v_query):
            results = retrieve("q", settings=s, store=store, threshold=1.5)
        assert len(results) == 1
        rc = results[0]
        assert rc.similarity == pytest.approx(1.0 - rc.distance, abs=1e-5)

    def test_pdf_page_is_none_for_non_pdf(self, tmp_path):
        v = _unit_vec(1.0, 0.0)
        chunk = _chunk_doc("text", "data/text_files/notes.txt")  # no page
        store = _store_with_chunks(tmp_path, [chunk], [v], "no-page")
        s = make_settings(tmp_path)
        with _mock_embed("q", v):
            results = retrieve("q", settings=s, store=store, threshold=1.5)
        assert results[0].page is None

    def test_uses_settings_top_k_when_not_overridden(self, tmp_path):
        from dataclasses import replace as dreplace
        s = dreplace(make_settings(tmp_path), top_k=2)
        v = _unit_vec(1.0, 0.0)
        chunks = [
            _chunk_doc(f"doc {i}", f"data/text_files/f{i}.txt")
            for i in range(5)
        ]
        store = _store_with_chunks(tmp_path, chunks, [v] * 5, "settings-topk")
        with _mock_embed("q", v):
            results = retrieve("q", settings=s, store=store, threshold=1.5)
        assert len(results) <= 2


# ============================================================ build_context ==


class TestBuildContext:
    def _make_chunk(self, text: str, file_name: str = "doc.txt",
                    source: str = "data/text_files/doc.txt",
                    page: int | None = None) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=f"{source}::c0",
            text=text,
            distance=0.1,
            similarity=0.9,
            source=source,
            file_name=file_name,
            file_type=file_name.rsplit(".", 1)[-1],
            page=page,
            chunk_index=0,
            chunk_total=1,
            metadata={},
        )

    def test_empty_chunks_returns_empty_string(self):
        assert build_context([]) == ""

    def test_single_chunk_includes_header_and_text(self):
        chunk = self._make_chunk("content here", file_name="notes.txt")
        result = build_context([chunk])
        assert "[Source 1: notes.txt]" in result
        assert "content here" in result

    def test_pdf_chunk_includes_page_in_header(self):
        chunk = self._make_chunk("pdf content", file_name="paper.pdf",
                                 source="data/pdf/paper.pdf", page=7)
        result = build_context([chunk])
        assert "page 7" in result

    def test_multiple_chunks_separated_by_delimiter(self):
        chunks = [
            self._make_chunk("first", file_name="a.txt", source="data/text_files/a.txt"),
            self._make_chunk("second", file_name="b.txt", source="data/text_files/b.txt"),
        ]
        result = build_context(chunks)
        assert "[Source 1:" in result
        assert "[Source 2:" in result
        assert "first" in result
        assert "second" in result

    def test_max_chars_limits_included_chunks(self):
        # Each chunk is ~100 chars; max_chars=150 should include only the first.
        long_text = "x" * 90
        chunks = [
            self._make_chunk(long_text, file_name="a.txt", source="data/text_files/a.txt"),
            self._make_chunk(long_text, file_name="b.txt", source="data/text_files/b.txt"),
        ]
        result = build_context(chunks, max_chars=100)
        assert "[Source 1:" in result
        assert "[Source 2:" not in result

    def test_first_chunk_always_included_even_if_long(self):
        """When the first chunk already exceeds max_chars, include it anyway."""
        chunk = self._make_chunk("x" * 500, file_name="big.txt",
                                 source="data/text_files/big.txt")
        result = build_context([chunk], max_chars=100)
        assert "[Source 1:" in result
        assert "x" * 10 in result

    def test_max_chars_zero_includes_all_chunks(self):
        chunks = [
            self._make_chunk(f"doc {i}", file_name=f"f{i}.txt",
                             source=f"data/text_files/f{i}.txt")
            for i in range(5)
        ]
        result = build_context(chunks, max_chars=0)
        for i in range(1, 6):
            assert f"[Source {i}:" in result

    def test_source_numbers_start_at_one(self):
        chunk = self._make_chunk("text")
        result = build_context([chunk])
        assert "[Source 1:" in result
        assert "[Source 0:" not in result


# ==================================================== build_source_references =


class TestBuildSourceReferences:
    def _make_rc(self, source: str, file_name: str, file_type: str,
                 page: int | None = None) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=f"{source}::c0",
            text="text",
            distance=0.1,
            similarity=0.9,
            source=source,
            file_name=file_name,
            file_type=file_type,
            page=page,
            chunk_index=0,
            chunk_total=1,
            metadata={},
        )

    def test_empty_chunks_returns_empty_list(self):
        assert build_source_references([]) == []

    def test_single_txt_chunk_no_page(self):
        rc = self._make_rc("data/text_files/ml.txt", "ml.txt", "txt")
        refs = build_source_references([rc])
        assert len(refs) == 1
        assert refs[0]["source"] == "data/text_files/ml.txt"
        assert refs[0]["file_name"] == "ml.txt"
        assert refs[0]["pages"] == []

    def test_pdf_chunks_accumulate_pages(self):
        chunks = [
            self._make_rc("data/pdf/paper.pdf", "paper.pdf", "pdf", page=3),
            self._make_rc("data/pdf/paper.pdf", "paper.pdf", "pdf", page=7),
            self._make_rc("data/pdf/paper.pdf", "paper.pdf", "pdf", page=3),  # dupe page
        ]
        refs = build_source_references(chunks)
        assert len(refs) == 1
        assert sorted(refs[0]["pages"]) == [3, 7]

    def test_multiple_sources_deduplicated(self):
        chunks = [
            self._make_rc("data/text_files/a.txt", "a.txt", "txt"),
            self._make_rc("data/pdf/b.pdf", "b.pdf", "pdf", page=1),
            self._make_rc("data/text_files/a.txt", "a.txt", "txt"),  # dupe source
        ]
        refs = build_source_references(chunks)
        assert len(refs) == 2
        sources = [r["source"] for r in refs]
        assert "data/text_files/a.txt" in sources
        assert "data/pdf/b.pdf" in sources

    def test_order_matches_first_occurrence(self):
        chunks = [
            self._make_rc("data/text_files/b.txt", "b.txt", "txt"),
            self._make_rc("data/text_files/a.txt", "a.txt", "txt"),
        ]
        refs = build_source_references(chunks)
        assert refs[0]["source"] == "data/text_files/b.txt"
        assert refs[1]["source"] == "data/text_files/a.txt"
