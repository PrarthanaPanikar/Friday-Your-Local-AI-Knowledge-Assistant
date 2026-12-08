"""Tests for retrieval transparency presenter (Phase 7A).

Coverage:
  - Empty chunk list
  - Single chunk from one source
  - Multiple chunks from one source
  - Multiple chunks from multiple sources
  - Missing page numbers
  - Rank calculation
  - Source share calculation
  - Distance/similarity rounding
  - Chunk grouping and deduplication
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.retrieval_presenter import build_retrieval_details
from app.schemas.chat import RetrievalDetailsOut, RetrievedChunkOut, SourceDetailOut


def make_chunk(
    chunk_id: str = "data/file.pdf::p1::c0",
    text: str = "Sample chunk text",
    distance: float = 0.35,
    similarity: float | None = None,
    source: str = "data/file.pdf",
    file_name: str = "file.pdf",
    file_type: str = "pdf",
    page: int | None = 1,
    chunk_index: int = 0,
    chunk_total: int = 5,
) -> SimpleNamespace:
    """Create a mock RetrievedChunk."""
    if similarity is None:
        similarity = 1.0 - distance
    return SimpleNamespace(
        chunk_id=chunk_id,
        text=text,
        distance=distance,
        similarity=similarity,
        source=source,
        file_name=file_name,
        file_type=file_type,
        page=page,
        chunk_index=chunk_index,
        chunk_total=chunk_total,
    )


class TestEmptyRetrieval:
    """Test handling of empty retrieval results."""

    def test_empty_chunks(self):
        """Empty chunk list returns zero-filled RetrievalDetailsOut."""
        result = build_retrieval_details([])

        assert result.retrieved_chunk_count == 0
        assert result.chunks == []
        assert result.sources == []


class TestSingleSourceRetrieval:
    """Test retrieval from one source document."""

    def test_single_chunk_one_source(self):
        """Single chunk from one source is properly detailed."""
        chunks = [
            make_chunk(
                chunk_id="data/file.pdf::p1::c0",
                text="First chunk",
                distance=0.3,
            )
        ]

        result = build_retrieval_details(chunks)

        assert result.retrieved_chunk_count == 1
        assert len(result.chunks) == 1
        assert len(result.sources) == 1

        # Check chunk details
        chunk_out = result.chunks[0]
        assert chunk_out.chunk_id == "data/file.pdf::p1::c0"
        assert chunk_out.text == "First chunk"
        assert chunk_out.rank == 1
        assert chunk_out.distance == 0.3
        assert chunk_out.similarity == 0.7
        assert chunk_out.page == 1
        assert chunk_out.file_name == "file.pdf"
        assert chunk_out.file_type == "pdf"

        # Check source details
        source_out = result.sources[0]
        assert source_out.file_name == "file.pdf"
        assert source_out.retrieved_chunk_count == 1
        assert source_out.source_share == 100.0
        assert len(source_out.chunk_ids) == 1
        assert source_out.chunk_ids[0] == "data/file.pdf::p1::c0"
        assert source_out.pages == [1]

    def test_multiple_chunks_one_source(self):
        """Multiple chunks from one source are ranked correctly."""
        chunks = [
            make_chunk(
                chunk_id="data/file.pdf::p1::c0",
                text="First chunk",
                distance=0.2,
                page=1,
                chunk_index=0,
            ),
            make_chunk(
                chunk_id="data/file.pdf::p2::c0",
                text="Second chunk",
                distance=0.4,
                page=2,
                chunk_index=0,
            ),
            make_chunk(
                chunk_id="data/file.pdf::p3::c0",
                text="Third chunk",
                distance=0.6,
                page=3,
                chunk_index=0,
            ),
        ]

        result = build_retrieval_details(chunks)

        assert result.retrieved_chunk_count == 3
        assert len(result.chunks) == 3

        # Verify rank order (best first)
        for rank, chunk_out in enumerate(result.chunks, start=1):
            assert chunk_out.rank == rank
            assert chunk_out.text == f"{'First' if rank == 1 else 'Second' if rank == 2 else 'Third'} chunk"

        # Verify source aggregation
        assert len(result.sources) == 1
        source_out = result.sources[0]
        assert source_out.retrieved_chunk_count == 3
        assert source_out.source_share == 100.0
        assert len(source_out.chunk_ids) == 3
        assert source_out.pages == [1, 2, 3]  # sorted


class TestMultiSourceRetrieval:
    """Test retrieval from multiple source documents."""

    def test_multiple_sources_equal_chunks(self):
        """Multiple sources with equal chunk counts show correct share."""
        chunks = [
            make_chunk(
                chunk_id="data/a.pdf::p1::c0",
                source="data/a.pdf",
                file_name="a.pdf",
                distance=0.2,
                page=1,
            ),
            make_chunk(
                chunk_id="data/b.txt::c0",
                source="data/b.txt",
                file_name="b.txt",
                file_type="txt",
                distance=0.3,
                page=None,
            ),
        ]

        result = build_retrieval_details(chunks)

        assert result.retrieved_chunk_count == 2
        assert len(result.sources) == 2

        # Verify source order (first appearance order)
        assert result.sources[0].file_name == "a.pdf"
        assert result.sources[1].file_name == "b.txt"

        # Verify source shares (50% each)
        for source_out in result.sources:
            assert source_out.retrieved_chunk_count == 1
            assert source_out.source_share == 50.0

    def test_multiple_sources_unequal_chunks(self):
        """Multiple sources with unequal chunk counts show correct share."""
        chunks = [
            make_chunk(
                chunk_id="data/a.pdf::p1::c0",
                source="data/a.pdf",
                file_name="a.pdf",
                distance=0.2,
                page=1,
            ),
            make_chunk(
                chunk_id="data/a.pdf::p2::c0",
                source="data/a.pdf",
                file_name="a.pdf",
                distance=0.3,
                page=2,
            ),
            make_chunk(
                chunk_id="data/b.txt::c0",
                source="data/b.txt",
                file_name="b.txt",
                file_type="txt",
                distance=0.4,
                page=None,
            ),
        ]

        result = build_retrieval_details(chunks)

        assert result.retrieved_chunk_count == 3

        # a.pdf should have 2/3 â‰ˆ 66.67%
        a_pdf = next(s for s in result.sources if s.file_name == "a.pdf")
        assert a_pdf.retrieved_chunk_count == 2
        assert a_pdf.source_share == 66.67

        # b.txt should have 1/3 â‰ˆ 33.33%
        b_txt = next(s for s in result.sources if s.file_name == "b.txt")
        assert b_txt.retrieved_chunk_count == 1
        assert b_txt.source_share == 33.33

    def test_source_order_preserved(self):
        """Sources appear in the order they first occur in chunks."""
        chunks = [
            make_chunk(
                chunk_id="data/z.txt::c0",
                source="data/z.txt",
                file_name="z.txt",
                file_type="txt",
                distance=0.1,
                page=None,
            ),
            make_chunk(
                chunk_id="data/a.pdf::p1::c0",
                source="data/a.pdf",
                file_name="a.pdf",
                distance=0.2,
                page=1,
            ),
            make_chunk(
                chunk_id="data/z.txt::c1",
                source="data/z.txt",
                file_name="z.txt",
                file_type="txt",
                distance=0.3,
                page=None,
            ),
        ]

        result = build_retrieval_details(chunks)

        # z.txt should appear first (appeared first in chunks list)
        assert result.sources[0].file_name == "z.txt"
        assert result.sources[1].file_name == "a.pdf"


class TestMissingMetadata:
    """Test handling of missing or None values in metadata."""

    def test_missing_page_number(self):
        """Chunks without page numbers (e.g., TXT files) have page=None."""
        chunks = [
            make_chunk(
                chunk_id="data/file.txt::c0",
                file_type="txt",
                page=None,
            ),
        ]

        result = build_retrieval_details(chunks)

        chunk_out = result.chunks[0]
        assert chunk_out.page is None

        source_out = result.sources[0]
        assert source_out.pages == []  # No pages for non-PDF sources

    def test_mixed_pages_and_no_pages(self):
        """Sources with mix of pages and no pages show only actual pages."""
        chunks = [
            make_chunk(
                chunk_id="data/file.pdf::p1::c0",
                source="data/file.pdf",
                file_name="file.pdf",
                page=1,
            ),
            make_chunk(
                chunk_id="data/file.pdf::c1",
                source="data/file.pdf",
                file_name="file.pdf",
                page=None,  # This shouldn't happen in practice
            ),
            make_chunk(
                chunk_id="data/file.pdf::p3::c0",
                source="data/file.pdf",
                file_name="file.pdf",
                page=3,
            ),
        ]

        result = build_retrieval_details(chunks)

        source_out = result.sources[0]
        assert source_out.pages == [1, 3]  # Only non-None pages


class TestDistanceAndSimilarity:
    """Test distance and similarity calculations."""

    def test_similarity_calculation(self):
        """Similarity is correctly calculated as 1 - distance."""
        test_cases = [
            (0.0, 1.0),    # Identical
            (0.35, 0.65),  # Moderate relevance
            (0.7, 0.3),    # Moderate relevance (threshold)
            (1.0, 0.0),    # Orthogonal
            (1.5, -0.5),   # Somewhat opposite
            (2.0, -1.0),   # Exactly opposite
        ]

        for distance, expected_similarity in test_cases:
            chunks = [make_chunk(distance=distance)]
            result = build_retrieval_details(chunks)

            chunk_out = result.chunks[0]
            assert abs(chunk_out.similarity - expected_similarity) < 0.001

    def test_rounding_to_six_decimals(self):
        """Distance and similarity are rounded to 6 decimals."""
        chunks = [
            make_chunk(
                distance=0.123456789,
            )
        ]

        result = build_retrieval_details(chunks)

        chunk_out = result.chunks[0]
        # 0.123456789 rounded to 6 decimals = 0.123457
        assert chunk_out.distance == 0.123457
        # 1 - 0.123457 = 0.876543
        assert chunk_out.similarity == 0.876543

    def test_source_share_rounding(self):
        """Source share is rounded to 2 decimals."""
        chunks = [
            make_chunk(chunk_id="a::c0", source="a", file_name="a", page=None),
            make_chunk(chunk_id="b::c0", source="b", file_name="b", page=None),
            make_chunk(chunk_id="c::c0", source="c", file_name="c", page=None),
        ]

        result = build_retrieval_details(chunks)

        # Each should be 1/3 â‰ˆ 33.333... rounded to 33.33
        for source_out in result.sources:
            assert source_out.source_share == 33.33


class TestRankCalculation:
    """Test that ranks are assigned correctly."""

    def test_ranks_sequential_from_one(self):
        """Chunk ranks start at 1 and increment by 1."""
        chunks = [
            make_chunk(chunk_id=f"c{i}", distance=0.1 + 0.1 * i)
            for i in range(5)
        ]

        result = build_retrieval_details(chunks)

        for rank, chunk_out in enumerate(result.chunks, start=1):
            assert chunk_out.rank == rank

    def test_ranks_independent_of_source(self):
        """Ranks are independent of which source the chunk comes from."""
        chunks = [
            make_chunk(
                chunk_id="a::c0",
                source="a",
                file_name="a",
                distance=0.1,
                page=None,
            ),
            make_chunk(
                chunk_id="b::c0",
                source="b",
                file_name="b",
                distance=0.2,
                page=None,
            ),
            make_chunk(
                chunk_id="a::c1",
                source="a",
                file_name="a",
                distance=0.3,
                page=None,
            ),
        ]

        result = build_retrieval_details(chunks)

        # Ranks should be 1, 2, 3 regardless of source
        for rank, chunk_out in enumerate(result.chunks, start=1):
            assert chunk_out.rank == rank


class TestChunkIdsInSource:
    """Test that chunk IDs are properly aggregated per source."""

    def test_chunk_ids_in_source(self):
        """Each source lists the chunk IDs of all its chunks."""
        chunks = [
            make_chunk(
                chunk_id="data/file.pdf::p1::c0",
                source="data/file.pdf",
                file_name="file.pdf",
                page=1,
            ),
            make_chunk(
                chunk_id="data/file.pdf::p2::c0",
                source="data/file.pdf",
                file_name="file.pdf",
                page=2,
            ),
        ]

        result = build_retrieval_details(chunks)

        source_out = result.sources[0]
        assert len(source_out.chunk_ids) == 2
        assert "data/file.pdf::p1::c0" in source_out.chunk_ids
        assert "data/file.pdf::p2::c0" in source_out.chunk_ids

    def test_chunk_ids_order_preserved(self):
        """Chunk IDs appear in the order they were retrieved."""
        chunks = [
            make_chunk(chunk_id="c0", source="a", file_name="a", page=None),
            make_chunk(chunk_id="c1", source="a", file_name="a", page=None),
            make_chunk(chunk_id="c2", source="a", file_name="a", page=None),
        ]

        result = build_retrieval_details(chunks)

        source_out = result.sources[0]
        assert source_out.chunk_ids == ["c0", "c1", "c2"]


class TestSourceShareDynamicCalculation:
    """Verify source_share is dynamically calculated, not hardcoded."""

    def test_four_chunks_distributed_2_1_1(self):
        """4 chunks: 2 from file_a (50%), 1 from file_b (25%), 1 from file_c (25%)."""
        chunks = [
            make_chunk(
                chunk_id="a::c0",
                source="data/a.pdf",
                file_name="a.pdf",
                file_type="pdf",
                distance=0.1,
                page=1,
            ),
            make_chunk(
                chunk_id="a::c1",
                source="data/a.pdf",
                file_name="a.pdf",
                file_type="pdf",
                distance=0.15,
                page=2,
            ),
            make_chunk(
                chunk_id="b::c0",
                source="data/b.txt",
                file_name="b.txt",
                file_type="txt",
                distance=0.2,
                page=None,
            ),
            make_chunk(
                chunk_id="c::c0",
                source="data/c.docx",
                file_name="c.docx",
                file_type="docx",
                distance=0.25,
                page=None,
            ),
        ]

        result = build_retrieval_details(chunks)

        # Verify total chunk count
        assert result.retrieved_chunk_count == 4

        # Verify source count
        assert len(result.sources) == 3

        # Verify source shares
        a_pdf = next(s for s in result.sources if s.file_name == "a.pdf")
        b_txt = next(s for s in result.sources if s.file_name == "b.txt")
        c_docx = next(s for s in result.sources if s.file_name == "c.docx")

        # a.pdf: 2/4 = 50%
        assert a_pdf.retrieved_chunk_count == 2
        assert a_pdf.source_share == 50.0

        # b.txt: 1/4 = 25%
        assert b_txt.retrieved_chunk_count == 1
        assert b_txt.source_share == 25.0

        # c.docx: 1/4 = 25%
        assert c_docx.retrieved_chunk_count == 1
        assert c_docx.source_share == 25.0

    def test_four_chunks_all_from_one_source(self):
        """4 chunks all from the same source: 100% share."""
        chunks = [
            make_chunk(
                chunk_id="a::c0",
                source="data/file.pdf",
                file_name="file.pdf",
                file_type="pdf",
                distance=0.1,
                page=1,
            ),
            make_chunk(
                chunk_id="a::c1",
                source="data/file.pdf",
                file_name="file.pdf",
                file_type="pdf",
                distance=0.15,
                page=1,
            ),
            make_chunk(
                chunk_id="a::c2",
                source="data/file.pdf",
                file_name="file.pdf",
                file_type="pdf",
                distance=0.2,
                page=2,
            ),
            make_chunk(
                chunk_id="a::c3",
                source="data/file.pdf",
                file_name="file.pdf",
                file_type="pdf",
                distance=0.25,
                page=3,
            ),
        ]

        result = build_retrieval_details(chunks)

        # Verify total chunk count
        assert result.retrieved_chunk_count == 4

        # Verify only one source
        assert len(result.sources) == 1

        # Verify source share is 100%
        source = result.sources[0]
        assert source.file_name == "file.pdf"
        assert source.retrieved_chunk_count == 4
        assert source.source_share == 100.0

    def test_source_share_denominator_is_total_chunks(self):
        """Verify the denominator in source_share calculation is total_chunks."""
        # This test verifies that source_share = (count / total_chunks * 100)
        # by checking multiple shares sum to 100% (or close due to rounding)
        chunks = [
            make_chunk(
                chunk_id=f"a::c{i}",
                source="data/a.txt",
                file_name="a.txt",
                file_type="txt",
                distance=0.1 + i * 0.01,
                page=None,
            )
            for i in range(3)
        ] + [
            make_chunk(
                chunk_id=f"b::c{i}",
                source="data/b.txt",
                file_name="b.txt",
                file_type="txt",
                distance=0.2 + i * 0.01,
                page=None,
            )
            for i in range(2)
        ]

        result = build_retrieval_details(chunks)

        # 5 total chunks: 3 from a (60%), 2 from b (40%)
        assert result.retrieved_chunk_count == 5

        a_txt = next(s for s in result.sources if s.file_name == "a.txt")
        b_txt = next(s for s in result.sources if s.file_name == "b.txt")

        assert a_txt.retrieved_chunk_count == 3
        assert a_txt.source_share == 60.0  # 3/5 * 100 = 60.0

        assert b_txt.retrieved_chunk_count == 2
        assert b_txt.source_share == 40.0  # 2/5 * 100 = 40.0

        # Verify shares sum to 100%
        total_share = a_txt.source_share + b_txt.source_share
        assert total_share == 100.0
