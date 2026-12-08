"""Stage B tests: text cleaning.

All tests use string literals only â€” no file I/O, no model downloads.
"""

from __future__ import annotations

from copy import deepcopy

import pytest
from langchain_core.documents import Document

from rag.cleaning import clean_document, clean_documents, clean_text


# ================================================================ clean_text ==


class TestCleanText:
    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_none_equivalent_passthrough(self):
        # clean_text should handle a string that is just whitespace
        assert clean_text("   \n\t  ") == ""

    def test_strips_leading_and_trailing_whitespace(self):
        assert clean_text("  hello world  ") == "hello world"

    def test_normalises_windows_line_endings(self):
        assert clean_text("line1\r\nline2") == "line1\nline2"

    def test_normalises_old_mac_line_endings(self):
        assert clean_text("line1\rline2") == "line1\nline2"

    def test_mixed_line_endings_all_normalised(self):
        result = clean_text("a\r\nb\rc\nd")
        assert result == "a\nb\nc\nd"

    def test_trailing_whitespace_removed_from_lines(self):
        result = clean_text("hello   \nworld  \n")
        assert result == "hello\nworld"

    def test_preserves_single_blank_line_between_paragraphs(self):
        text = "paragraph one\n\nparagraph two"
        assert clean_text(text) == "paragraph one\n\nparagraph two"

    def test_collapses_three_blank_lines_to_one_blank_line(self):
        text = "para one\n\n\n\npara two"
        result = clean_text(text)
        assert result == "para one\n\npara two"

    def test_collapses_many_blank_lines_to_one_blank_line(self):
        text = "top\n\n\n\n\n\n\nbottom"
        result = clean_text(text)
        assert result == "top\n\nbottom"

    def test_exactly_two_newlines_preserved(self):
        text = "a\n\nb"
        assert clean_text(text) == "a\n\nb"

    def test_collapses_inline_multiple_spaces(self):
        result = clean_text("word1   word2    word3")
        assert result == "word1 word2 word3"

    def test_collapses_tabs_to_single_space(self):
        result = clean_text("col1\t\tcol2\t\t\tcol3")
        assert result == "col1 col2 col3"

    def test_newline_boundary_preserved_spaces_collapsed(self):
        # The cleaner does not split on newlines, but _INLINE_WHITESPACE fires
        # within any run of spaces/tabs on a single line, including leading
        # indentation.  "  indented" (two spaces) â†’ " indented" (one space).
        result = clean_text("line one\n  indented line")
        assert result == "line one\n indented line"
        # The newline itself is preserved â€” lines are not merged.
        assert "\n" in result

    def test_preserves_technical_content_hyphens(self):
        text = "attention-is-all-you-need equation x_1 + x_2 = y"
        assert "-" in clean_text(text)
        assert "x_1" in clean_text(text)

    def test_preserves_numbers_and_punctuation(self):
        text = "accuracy: 99.7%, F1-score = 0.983"
        result = clean_text(text)
        assert "99.7%" in result
        assert "0.983" in result

    def test_pdf_typical_whitespace_noise(self):
        # Typical PDF extraction output: extra spaces, blank lines between slides
        raw = "  Introduction  \n\n\n\n  This paper proposes   attention  \n  mechanism.  \n"
        result = clean_text(raw)
        assert result.startswith("Introduction")
        assert "\n\n\n" not in result
        assert "attention  " not in result

    def test_already_clean_text_unchanged(self):
        text = "clean paragraph one\n\nclean paragraph two"
        assert clean_text(text) == text

    def test_single_word_no_whitespace(self):
        assert clean_text("hello") == "hello"

    def test_newline_only_string(self):
        assert clean_text("\n\n\n") == ""


# ============================================================ clean_document ==


class TestCleanDocument:
    def _doc(self, content: str, **meta) -> Document:
        return Document(page_content=content, metadata={"source": "test.txt", **meta})

    def test_returns_new_document_not_original(self):
        doc = self._doc("hello   world")
        result = clean_document(doc)
        assert result is not doc

    def test_cleans_page_content(self):
        doc = self._doc("  hello   \r\nworld  ")
        result = clean_document(doc)
        assert result.page_content == "hello\nworld"

    def test_all_metadata_preserved(self):
        doc = self._doc(
            "text", source="data/pdf/paper.pdf", page=3, file_type="pdf",
            file_hash="abc123", chunk_index=0
        )
        result = clean_document(doc)
        assert result.metadata == doc.metadata

    def test_already_clean_returns_same_object(self):
        doc = self._doc("already clean\n\nparagraph")
        result = clean_document(doc)
        # When content is unchanged, clean_document returns the same object.
        assert result is doc

    def test_does_not_mutate_original(self):
        original_content = "  dirty   \r\n  content  "
        doc = self._doc(original_content)
        _ = clean_document(doc)
        assert doc.page_content == original_content

    def test_whitespace_only_content_becomes_empty(self):
        doc = self._doc("   \n\n\n   ")
        result = clean_document(doc)
        assert result.page_content == ""


# =========================================================== clean_documents ==


class TestCleanDocuments:
    def test_empty_list_returns_empty(self):
        assert clean_documents([]) == []

    def test_cleans_all_documents(self):
        docs = [
            Document(page_content="  hello  ", metadata={"source": "a.txt"}),
            Document(page_content="world\r\n", metadata={"source": "b.txt"}),
        ]
        results = clean_documents(docs)
        assert len(results) == 2
        assert results[0].page_content == "hello"
        assert results[1].page_content == "world"

    def test_drops_documents_that_become_empty(self):
        docs = [
            Document(page_content="  \n  ", metadata={"source": "empty.txt"}),
            Document(page_content="keep this", metadata={"source": "keep.txt"}),
        ]
        results = clean_documents(docs)
        assert len(results) == 1
        assert results[0].page_content == "keep this"

    def test_preserves_document_order(self):
        docs = [
            Document(page_content=f"doc {i}", metadata={"source": f"f{i}.txt"})
            for i in range(5)
        ]
        results = clean_documents(docs)
        assert [r.page_content for r in results] == [f"doc {i}" for i in range(5)]

    def test_all_empty_documents_returns_empty_list(self):
        docs = [
            Document(page_content="  ", metadata={"source": f"e{i}.txt"})
            for i in range(3)
        ]
        assert clean_documents(docs) == []
