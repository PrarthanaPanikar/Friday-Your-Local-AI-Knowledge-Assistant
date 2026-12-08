"""Stage C tests: document chunking.

No file I/O, no model downloads.  All tests use in-memory Documents.
"""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from rag.chunking import _make_chunk_id, chunk_document, chunk_documents
from rag.config import Settings, get_settings
from tests.helpers import make_settings


# ------------------------------------------------------------------ helpers --

def _doc(content: str, source: str = "data/text_files/test.txt", **extra_meta) -> Document:
    return Document(page_content=content, metadata={"source": source, **extra_meta})


def _pdf_doc(content: str, page: int = 1, source: str = "data/pdf/paper.pdf") -> Document:
    return Document(
        page_content=content,
        metadata={"source": source, "page": page, "file_type": "pdf"},
    )


def _settings(tmp_path, chunk_size=200, chunk_overlap=20) -> Settings:
    from dataclasses import replace
    base = make_settings(tmp_path)
    return replace(base, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


# ============================================================= _make_chunk_id ==


class TestMakeChunkId:
    def test_pdf_includes_page_and_index(self):
        cid = _make_chunk_id("data/pdf/paper.pdf", page=3, chunk_index=0)
        assert cid == "data/pdf/paper.pdf::p3::c0"

    def test_txt_omits_page(self):
        cid = _make_chunk_id("data/text_files/ml.txt", page=None, chunk_index=2)
        assert cid == "data/text_files/ml.txt::c2"

    def test_different_indices_produce_different_ids(self):
        ids = {_make_chunk_id("src.txt", None, i) for i in range(5)}
        assert len(ids) == 5

    def test_different_pages_produce_different_ids(self):
        ids = {_make_chunk_id("paper.pdf", p, 0) for p in range(1, 6)}
        assert len(ids) == 5

    def test_id_is_deterministic(self):
        a = _make_chunk_id("data/pdf/x.pdf", 2, 0)
        b = _make_chunk_id("data/pdf/x.pdf", 2, 0)
        assert a == b


# =========================================================== chunk_document ==


class TestChunkDocument:
    def test_short_text_returns_one_chunk(self, tmp_path):
        s = _settings(tmp_path, chunk_size=500, chunk_overlap=50)
        doc = _doc("Short text that fits in one chunk easily.")
        chunks = chunk_document(doc, s)
        assert len(chunks) == 1

    def test_long_text_produces_multiple_chunks(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=10)
        # ~300 chars â€” should produce several chunks at chunk_size=50
        content = "word " * 60
        doc = _doc(content)
        chunks = chunk_document(doc, s)
        assert len(chunks) > 1

    def test_chunk_size_is_respected(self, tmp_path):
        s = _settings(tmp_path, chunk_size=100, chunk_overlap=0)
        content = "a" * 300
        doc = _doc(content)
        chunks = chunk_document(doc, s)
        for chunk in chunks:
            assert len(chunk.page_content) <= s.chunk_size + 20  # small splitter margin

    def test_overlap_causes_shared_content(self, tmp_path):
        s = _settings(tmp_path, chunk_size=80, chunk_overlap=20)
        # Build content with a recognisable marker at the overlap boundary.
        content = ("AAAA " * 16) + "MARKER " + ("BBBB " * 16)
        doc = _doc(content)
        chunks = chunk_document(doc, s)
        full_text = " ".join(c.page_content for c in chunks)
        # The marker should appear in at least one chunk.
        assert "MARKER" in full_text

    def test_empty_document_returns_empty_list(self, tmp_path):
        s = _settings(tmp_path)
        assert chunk_document(_doc(""), s) == []

    def test_whitespace_only_document_returns_empty_list(self, tmp_path):
        s = _settings(tmp_path)
        assert chunk_document(_doc("   \n\n   "), s) == []

    def test_source_metadata_copied_to_every_chunk(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=5)
        doc = _doc("word " * 60, source="data/text_files/ml.txt", file_type="txt")
        chunks = chunk_document(doc, s)
        for chunk in chunks:
            assert chunk.metadata["source"] == "data/text_files/ml.txt"
            assert chunk.metadata["file_type"] == "txt"

    def test_pdf_page_metadata_preserved_in_every_chunk(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=5)
        doc = _pdf_doc("word " * 60, page=7)
        chunks = chunk_document(doc, s)
        for chunk in chunks:
            assert chunk.metadata["page"] == 7

    def test_chunk_index_is_zero_based_sequential(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=0)
        doc = _doc("word " * 60)
        chunks = chunk_document(doc, s)
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_chunk_total_matches_number_of_chunks(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=0)
        doc = _doc("word " * 60)
        chunks = chunk_document(doc, s)
        for chunk in chunks:
            assert chunk.metadata["chunk_total"] == len(chunks)

    def test_chunk_id_format_txt(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=0)
        doc = _doc("word " * 60, source="data/text_files/notes.txt")
        chunks = chunk_document(doc, s)
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_id"] == f"data/text_files/notes.txt::c{i}"

    def test_chunk_id_format_pdf_with_page(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=0)
        doc = _pdf_doc("word " * 60, page=4)
        chunks = chunk_document(doc, s)
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_id"] == f"data/pdf/paper.pdf::p4::c{i}"

    def test_chunk_ids_are_unique_within_document(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=10)
        doc = _doc("word " * 100)
        chunks = chunk_document(doc, s)
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids))

    def test_does_not_mutate_original_document(self, tmp_path):
        s = _settings(tmp_path)
        content = "original content"
        doc = _doc(content)
        original_meta = dict(doc.metadata)
        chunk_document(doc, s)
        assert doc.page_content == content
        assert doc.metadata == original_meta

    def test_single_character_chunk_size_still_works(self, tmp_path):
        from dataclasses import replace
        base = make_settings(tmp_path)
        s = replace(base, chunk_size=10, chunk_overlap=0)
        doc = _doc("hello world foo bar")
        chunks = chunk_document(doc, s)
        assert len(chunks) >= 1
        combined = "".join(c.page_content for c in chunks)
        assert "hello" in combined


# ========================================================== chunk_documents ==


class TestChunkDocuments:
    def test_empty_input_returns_empty(self, tmp_path):
        s = _settings(tmp_path)
        assert chunk_documents([], s) == []

    def test_flat_list_contains_all_chunks(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=0)
        docs = [_doc("word " * 60, source=f"data/text_files/f{i}.txt") for i in range(3)]
        all_chunks = chunk_documents(docs, s)
        # Every chunk must trace back to one of the input sources.
        sources = {c.metadata["source"] for c in all_chunks}
        assert sources == {"data/text_files/f0.txt", "data/text_files/f1.txt", "data/text_files/f2.txt"}

    def test_chunk_ids_are_unique_across_documents(self, tmp_path):
        s = _settings(tmp_path, chunk_size=50, chunk_overlap=0)
        docs = [_doc("word " * 60, source=f"data/text_files/f{i}.txt") for i in range(5)]
        chunks = chunk_documents(docs, s)
        ids = [c.metadata["chunk_id"] for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs found"

    def test_uses_default_settings_when_none_given(self, monkeypatch, tmp_path):
        # Patch get_settings so the default is our test settings.
        from dataclasses import replace
        base = make_settings(tmp_path)
        s = replace(base, chunk_size=200, chunk_overlap=20)
        monkeypatch.setattr("rag.chunking.get_settings", lambda: s)
        doc = _doc("word " * 100)
        # Should not raise.
        chunks = chunk_documents([doc])
        assert len(chunks) >= 1
