"""Stage E tests: ChromaDB persistent vector store.

All tests use a ``PersistentClient`` pointed at pytest's ``tmp_path`` fixture,
giving each test its own isolated on-disk database.

Why not EphemeralClient?
------------------------
``chromadb.EphemeralClient()`` instances in the same process share one
in-memory database.  If a fast test stores 8-dim vectors under a collection
name, and a later test (or the live embedding test) tries to insert 384-dim
vectors under the same collection name in a different EphemeralClient instance,
ChromaDB raises ``InvalidArgumentError: dimension mismatch``.
Using ``PersistentClient(path=unique_tmp_path)`` gives true per-test isolation
because each ``tmp_path`` is a unique directory created by pytest.

Distance / threshold semantics tested here
------------------------------------------
ChromaDB cosine space: ``distance = 1 âˆ’ cosine_similarity``  (range 0â€¦2).

  distance 0.0 â†’ identical  (cosine_sim = 1.0)
  distance 1.0 â†’ orthogonal (cosine_sim = 0.0)
  distance 2.0 â†’ opposite   (cosine_sim = âˆ’1.0)

Retrieval should return results sorted ascending by distance (best first).
Threshold filtering (distance < threshold) is enforced in retrieval.py, not
here â€” this module only tests the raw distance values coming out of ChromaDB.
"""

from __future__ import annotations

import math

import chromadb
import pytest
from langchain_core.documents import Document

from rag.vector_store import ChromaVectorStore, _sanitise_metadata, clear_store_cache


# ------------------------------------------------------------------ helpers --

def _isolated_store(tmp_path, collection_name: str = "test-collection") -> ChromaVectorStore:
    """Return a ChromaVectorStore backed by a PersistentClient in ``tmp_path``.

    Each call with a distinct ``tmp_path`` (pytest's per-test fixture) gets a
    fully isolated database.  Unlike EphemeralClient, PersistentClient
    instances at different paths do NOT share state within the same process.
    """
    from dataclasses import replace
    from tests.helpers import make_settings

    settings = make_settings(tmp_path)
    settings = replace(settings, collection_name=collection_name)
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return ChromaVectorStore(settings=settings, client=client)


def _chunk(text: str, source: str = "data/text_files/test.txt",
           chunk_index: int = 0, page: int | None = None) -> Document:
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


def _unit_vec(*components: float) -> list[float]:
    """Return a normalised vector from the given components."""
    norm = math.sqrt(sum(x * x for x in components))
    return [x / norm for x in components]


# ============================================================= upsert / query =


class TestUpsertAndQuery:
    def test_upsert_and_query_returns_result(self, tmp_path):
        store = _isolated_store(tmp_path)
        vec = _unit_vec(1.0, 0.0, 0.0)
        store.upsert_chunks([_chunk("hello world")], [vec])
        results = store.query(vec, n_results=1)
        assert len(results) == 1
        assert results[0].text == "hello world"

    def test_query_returns_most_similar_first(self, tmp_path):
        store = _isolated_store(tmp_path, "test-order")
        v_query = _unit_vec(1.0, 0.0)
        v_a = _unit_vec(1.0, 0.0)   # distance 0 (identical)
        v_b = _unit_vec(0.0, 1.0)   # distance 1 (orthogonal)
        store.upsert_chunks(
            [_chunk("identical", source="data/text_files/a.txt"),
             _chunk("orthogonal", source="data/text_files/b.txt")],
            [v_a, v_b],
        )
        results = store.query(v_query, n_results=2)
        assert results[0].text == "identical"
        assert results[1].text == "orthogonal"

    def test_distance_semantics_identical_vector(self, tmp_path):
        """Verified: identical vectors give distance = 0.0 in cosine space."""
        store = _isolated_store(tmp_path, "test-dist-same")
        v = _unit_vec(1.0, 0.0, 0.0)
        store.upsert_chunks([_chunk("same")], [v])
        results = store.query(v, n_results=1)
        assert results[0].distance == pytest.approx(0.0, abs=1e-5)

    def test_distance_semantics_orthogonal_vector(self, tmp_path):
        """Verified: orthogonal vectors give distance = 1.0 in cosine space."""
        store = _isolated_store(tmp_path, "test-dist-orth")
        v_stored = _unit_vec(1.0, 0.0)
        v_query = _unit_vec(0.0, 1.0)
        store.upsert_chunks([_chunk("orthogonal")], [v_stored])
        results = store.query(v_query, n_results=1)
        assert results[0].distance == pytest.approx(1.0, abs=1e-5)

    def test_distance_semantics_opposite_vector(self, tmp_path):
        """Verified: opposite vectors give distance = 2.0 in cosine space."""
        store = _isolated_store(tmp_path, "test-dist-opp")
        v_stored = _unit_vec(1.0, 0.0)
        v_query = _unit_vec(-1.0, 0.0)
        store.upsert_chunks([_chunk("opposite")], [v_stored])
        results = store.query(v_query, n_results=1)
        assert results[0].distance == pytest.approx(2.0, abs=1e-5)

    def test_distance_range_is_zero_to_two(self, tmp_path):
        """All distances must be in [0, 2] â€” the full cosine distance range."""
        store = _isolated_store(tmp_path, "test-dist-range")
        import random
        rng = random.Random(42)
        vecs = []
        chunks = []
        for i in range(10):
            raw = [rng.gauss(0, 1) for _ in range(8)]
            norm = math.sqrt(sum(x * x for x in raw))
            vecs.append([x / norm for x in raw])
            chunks.append(_chunk(f"doc {i}", source=f"data/text_files/f{i}.txt", chunk_index=i))
        store.upsert_chunks(chunks, vecs)
        query_vec = vecs[0]
        results = store.query(query_vec, n_results=10)
        for r in results:
            assert 0.0 <= r.distance <= 2.0 + 1e-5, f"Unexpected distance {r.distance}"

    def test_query_empty_store_returns_empty_list(self, tmp_path):
        store = _isolated_store(tmp_path, "test-empty")
        results = store.query(_unit_vec(1.0, 0.0), n_results=5)
        assert results == []

    def test_n_results_capped_at_collection_size(self, tmp_path):
        store = _isolated_store(tmp_path, "test-cap")
        v = _unit_vec(1.0, 0.0)
        store.upsert_chunks([_chunk("only one")], [v])
        results = store.query(v, n_results=100)
        assert len(results) == 1

    def test_metadata_roundtrips_through_store(self, tmp_path):
        store = _isolated_store(tmp_path, "test-meta")
        v = _unit_vec(1.0, 0.0, 0.0)
        chunk = _chunk("text", source="data/pdf/paper.pdf", page=3)
        store.upsert_chunks([chunk], [v])
        results = store.query(v, n_results=1)
        meta = results[0].metadata
        assert meta["source"] == "data/pdf/paper.pdf"
        assert meta["page"] == 3

    def test_chunk_id_is_preserved(self, tmp_path):
        store = _isolated_store(tmp_path, "test-chunk-id")
        v = _unit_vec(1.0, 0.0)
        chunk = _chunk("text", source="data/text_files/notes.txt", chunk_index=5)
        store.upsert_chunks([chunk], [v])
        results = store.query(v, n_results=1)
        assert results[0].chunk_id == "data/text_files/notes.txt::c5"

    def test_upsert_empty_list_does_not_raise(self, tmp_path):
        store = _isolated_store(tmp_path, "test-empty-upsert")
        store.upsert_chunks([], [])

    def test_mismatched_lengths_raise_value_error(self, tmp_path):
        store = _isolated_store(tmp_path, "test-mismatch")
        v = _unit_vec(1.0, 0.0)
        with pytest.raises(ValueError, match="same length"):
            store.upsert_chunks([_chunk("a"), _chunk("b")], [v])

    def test_missing_chunk_id_raises_value_error(self, tmp_path):
        store = _isolated_store(tmp_path, "test-no-id")
        chunk = Document(page_content="text", metadata={"source": "x.txt"})
        v = _unit_vec(1.0, 0.0)
        with pytest.raises(ValueError, match="chunk_id"):
            store.upsert_chunks([chunk], [v])


# ============================================================= upsert dedup ==


class TestUpsertDeduplication:
    def test_upserting_same_id_replaces_old_content(self, tmp_path):
        store = _isolated_store(tmp_path, "test-dedup")
        v = _unit_vec(1.0, 0.0)
        chunk_v1 = _chunk("version one", source="data/text_files/f.txt", chunk_index=0)
        chunk_v2 = _chunk("version two", source="data/text_files/f.txt", chunk_index=0)
        store.upsert_chunks([chunk_v1], [v])
        store.upsert_chunks([chunk_v2], [v])
        results = store.query(v, n_results=5)
        texts = [r.text for r in results]
        assert "version two" in texts
        assert "version one" not in texts

    def test_collection_count_does_not_grow_on_re_upsert(self, tmp_path):
        store = _isolated_store(tmp_path, "test-count")
        v = _unit_vec(1.0, 0.0)
        chunk = _chunk("content", source="data/text_files/file.txt")
        store.upsert_chunks([chunk], [v])
        store.upsert_chunks([chunk], [v])
        info = store.get_collection_info()
        assert info["count"] == 1


# ============================================================= delete ==


class TestDeleteBySource:
    def test_deletes_all_chunks_for_source(self, tmp_path):
        store = _isolated_store(tmp_path, "test-delete")
        v = _unit_vec(1.0, 0.0)
        chunks = [
            _chunk("a", source="data/text_files/keep.txt", chunk_index=0),
            _chunk("b", source="data/pdf/remove.pdf", chunk_index=0),
            _chunk("c", source="data/pdf/remove.pdf", chunk_index=1),
        ]
        store.upsert_chunks(chunks, [v, v, v])
        deleted = store.delete_by_source("data/pdf/remove.pdf")
        assert deleted == 2
        assert store.get_collection_info()["count"] == 1

    def test_delete_nonexistent_source_returns_zero(self, tmp_path):
        store = _isolated_store(tmp_path, "test-del-none")
        assert store.delete_by_source("does/not/exist.txt") == 0

    def test_deleted_chunks_not_returned_in_queries(self, tmp_path):
        store = _isolated_store(tmp_path, "test-del-query")
        v = _unit_vec(1.0, 0.0)
        store.upsert_chunks(
            [_chunk("removed", source="data/text_files/gone.txt")], [v]
        )
        store.delete_by_source("data/text_files/gone.txt")
        results = store.query(v, n_results=5)
        assert all(r.metadata.get("source") != "data/text_files/gone.txt" for r in results)


# ================================================================== reset ==


class TestReset:
    def test_reset_clears_all_chunks(self, tmp_path):
        store = _isolated_store(tmp_path, "test-reset")
        v = _unit_vec(1.0, 0.0)
        store.upsert_chunks([_chunk("data")], [v])
        assert store.get_collection_info()["count"] == 1
        store.reset()
        assert store.get_collection_info()["count"] == 0

    def test_reset_then_upsert_works(self, tmp_path):
        store = _isolated_store(tmp_path, "test-reset-upsert")
        v = _unit_vec(1.0, 0.0)
        store.upsert_chunks([_chunk("before")], [v])
        store.reset()
        store.upsert_chunks([_chunk("after")], [v])
        results = store.query(v, n_results=1)
        assert results[0].text == "after"


# ============================================================ collection info =


class TestCollectionInfo:
    def test_info_contains_name_and_count(self, tmp_path):
        store = _isolated_store(tmp_path, "test-info")
        info = store.get_collection_info()
        assert info["name"] == "test-info"
        assert info["count"] == 0

    def test_count_increments_after_upsert(self, tmp_path):
        store = _isolated_store(tmp_path, "test-info-count")
        v = _unit_vec(1.0, 0.0)
        store.upsert_chunks([_chunk("x"), _chunk("y", chunk_index=1)], [v, v])
        assert store.get_collection_info()["count"] == 2


# ======================================================= regression: isolation =


class TestStoreIsolation:
    """Regression tests for the EphemeralClient dimension-mismatch bug.

    Root cause: EphemeralClient instances in the same process share one
    in-memory database.  If test A stores 8-dim vectors, test B (using a
    different EphemeralClient) hits the same collection and fails with
    ``InvalidArgumentError: dimension mismatch`` when it tries to store
    384-dim vectors.

    The fix is to use PersistentClient with unique tmp_path per test,
    which gives each test a truly isolated database directory.
    """

    def test_two_stores_with_different_tmp_paths_are_isolated(self, tmp_path):
        """Vectors stored in one database must not appear in another."""
        path_a = tmp_path / "db_a"
        path_b = tmp_path / "db_b"
        path_a.mkdir()
        path_b.mkdir()

        from dataclasses import replace
        from tests.helpers import make_settings

        s = make_settings(tmp_path)
        s = replace(s, collection_name="test-isolation")

        client_a = chromadb.PersistentClient(path=str(path_a))
        client_b = chromadb.PersistentClient(path=str(path_b))

        store_a = ChromaVectorStore(settings=s, client=client_a)
        store_b = ChromaVectorStore(settings=s, client=client_b)

        v8 = _unit_vec(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        store_a.upsert_chunks([_chunk("eight-dim content")], [v8])

        # store_b has an isolated database â€” count must be 0, not 1.
        assert store_b.get_collection_info()["count"] == 0

    def test_different_vector_dimensions_in_different_stores_do_not_conflict(
        self, tmp_path
    ):
        """Storing 8-dim vectors in one isolated store must not prevent another
        isolated store from storing 384-dim vectors in a same-named collection."""
        path_a = tmp_path / "db_8dim"
        path_b = tmp_path / "db_384dim"
        path_a.mkdir()
        path_b.mkdir()

        from dataclasses import replace
        from tests.helpers import make_settings

        s = make_settings(tmp_path)
        s = replace(s, collection_name="rag-documents")

        client_a = chromadb.PersistentClient(path=str(path_a))
        client_b = chromadb.PersistentClient(path=str(path_b))

        store_a = ChromaVectorStore(settings=s, client=client_a)
        store_b = ChromaVectorStore(settings=s, client=client_b)

        # 8-dim insert into store_a.
        v8 = [1.0 / math.sqrt(8)] * 8
        store_a.upsert_chunks([_chunk("eight dim doc")], [v8])

        # 384-dim insert into store_b must not raise, even though store_a used
        # the same collection name with a different dimension.
        v384 = [1.0 / math.sqrt(384)] * 384
        store_b.upsert_chunks(
            [_chunk("three-eighty-four dim doc", source="data/text_files/large.txt")],
            [v384],
        )
        results = store_b.query(v384, n_results=1)
        assert results[0].text == "three-eighty-four dim doc"


# ============================================================ _sanitise_metadata =


class TestSanitiseMetadata:
    def test_none_values_are_dropped(self):
        result = _sanitise_metadata({"key": None, "other": "value"})
        assert "key" not in result
        assert result["other"] == "value"

    def test_empty_string_values_are_dropped(self):
        result = _sanitise_metadata({"blank": "   ", "ok": "text"})
        assert "blank" not in result
        assert result["ok"] == "text"

    def test_int_float_bool_pass_through(self):
        result = _sanitise_metadata({"i": 1, "f": 3.14, "b": False})
        assert result == {"i": 1, "f": 3.14, "b": False}

    def test_nested_values_are_stringified(self):
        result = _sanitise_metadata({"nested": [1, 2, 3]})
        assert isinstance(result["nested"], str)

    def test_string_whitespace_is_stripped(self):
        result = _sanitise_metadata({"key": "  hello  "})
        assert result["key"] == "hello"
