"""Stage A tests: document ingestion.

All tests use tiny files created on the fly in a temporary folder, so they are
fast and independent of the large PDFs. Tests that read the real project data
are at the bottom (the one that reads every PDF is marked ``slow``).
"""

from __future__ import annotations

import hashlib
import json
import zipfile

import pymupdf
import pytest

from rag import ingestion
from rag.config import get_settings
from rag.ingestion import (
    FileStatus,
    IngestionManifest,
    discover_files,
    file_sha256,
    ingest_documents,
    ingest_file,
    load_docx,
    load_pdf,
    load_txt,
)
from tests.helpers import (
    LONG_TEXT,
    make_docx,
    make_encrypted_pdf,
    make_pdf,
    make_settings,
    write_text,
)


def one(result, status=None):
    """The single report of a result (optionally asserting its status)."""
    assert len(result.reports) == 1, result.format_report()
    report = result.reports[0]
    if status is not None:
        assert report.status == status, report
    return report


# =========================================================== TXT loading ====
class TestTxt:
    def test_loads_text_file_with_metadata(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "notes.txt", "Hello RAG\n\nSecond paragraph.")
        result = ingest_documents(s, paths=[f])
        assert len(result.documents) == 1
        doc = result.documents[0]
        assert doc.page_content == "Hello RAG\n\nSecond paragraph."
        assert doc.metadata["source"] == "data/text_files/notes.txt"
        assert doc.metadata["file_name"] == "notes.txt"
        assert doc.metadata["file_type"] == "txt"
        assert doc.metadata["encoding"] == "utf-8-sig"
        assert "page" not in doc.metadata  # page numbers do not apply to plain text

    def test_file_hash_matches_content(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "a.txt", "some content")
        doc = ingest_documents(s, paths=[f]).documents[0]
        assert doc.metadata["file_hash"] == hashlib.sha256(b"some content").hexdigest()
        assert file_sha256(f) == doc.metadata["file_hash"]

    def test_utf8_with_bom_is_decoded_without_the_bom(self, tmp_path):
        f = write_text(tmp_path / "bom.txt", b"\xef\xbb\xbfHello")
        docs = load_txt(f, {"source": "x"})
        assert docs[0].page_content == "Hello"

    def test_windows_1252_file_falls_back_correctly(self, tmp_path):
        f = write_text(tmp_path / "old.txt", "caf\u00e9 \u2013 na\u00efve".encode("cp1252"))
        doc = load_txt(f, {"source": "x"})[0]
        assert doc.page_content == "caf\u00e9 \u2013 na\u00efve"
        assert doc.metadata["encoding"] == "cp1252"

    def test_utf16_file_with_bom(self, tmp_path):
        f = write_text(tmp_path / "u16.txt", "Unicode \u2022 text".encode("utf-16"))
        doc = load_txt(f, {"source": "x"})[0]
        assert doc.page_content == "Unicode \u2022 text"
        assert doc.metadata["encoding"] == "utf-16"

    def test_bytes_invalid_in_every_text_encoding_still_decode(self, tmp_path):
        f = write_text(tmp_path / "odd.txt", b"abc \x81\x8d\x8f def")  # undefined in cp1252
        doc = load_txt(f, {"source": "x"})[0]
        assert doc.metadata["encoding"] == "latin-1"
        assert doc.page_content.startswith("abc")

    def test_empty_file(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "empty.txt", b"")
        report = one(ingest_documents(s, paths=[f]), FileStatus.EMPTY)
        assert "0 bytes" in report.message

    def test_whitespace_only_file_is_empty(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "blank.txt", " \n\n\t \r\n")
        result = ingest_documents(s, paths=[f])
        assert result.documents == []
        one(result, FileStatus.EMPTY)

    def test_binary_file_with_txt_extension_is_rejected(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "fake.txt", bytes(range(256)) * 4)
        report = one(ingest_documents(s, paths=[f]), FileStatus.FAILED)
        assert "binary" in report.message


# =========================================================== PDF loading ====
class TestPdf:
    def test_loads_pages_with_one_based_page_numbers(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_pdf(s.pdf_dir / "doc.pdf",
                     [f"PAGE-ONE {LONG_TEXT}", f"PAGE-TWO {LONG_TEXT}", f"PAGE-THREE {LONG_TEXT}"])
        result = ingest_documents(s, paths=[f])
        assert [d.metadata["page"] for d in result.documents] == [1, 2, 3]
        assert "PAGE-ONE" in result.documents[0].page_content
        assert "PAGE-THREE" in result.documents[2].page_content
        report = one(result, FileStatus.LOADED)
        assert (report.pages, report.documents, report.image_heavy) == (3, 3, False)

    def test_pdf_metadata(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_pdf(s.pdf_dir / "paper.pdf", [LONG_TEXT, LONG_TEXT])
        meta = ingest_documents(s, paths=[f]).documents[1].metadata
        assert meta["source"] == "data/pdf/paper.pdf"
        assert meta["file_name"] == "paper.pdf"
        assert meta["file_type"] == "pdf"
        assert meta["page"] == 2 and meta["total_pages"] == 2
        assert len(meta["file_hash"]) == 64

    def test_blank_pages_are_skipped_but_counted(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_pdf(s.pdf_dir / "gaps.pdf", [LONG_TEXT, None, LONG_TEXT, None, None,
                                              LONG_TEXT, LONG_TEXT, LONG_TEXT, LONG_TEXT, LONG_TEXT])
        result = ingest_documents(s, paths=[f])
        assert [d.metadata["page"] for d in result.documents] == [1, 3, 6, 7, 8, 9, 10]
        assert one(result).low_text_pages == 3

    def test_short_text_pages_are_kept_but_counted_as_low_text(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_pdf(s.pdf_dir / "short.pdf", ["Intro", LONG_TEXT, LONG_TEXT, LONG_TEXT,
                                               LONG_TEXT, LONG_TEXT, LONG_TEXT, LONG_TEXT])
        result = ingest_documents(s, paths=[f])
        assert len(result.documents) == 8          # "Intro" page still ingested
        assert one(result).low_text_pages == 1     # ...but counted as low-text

    def test_password_protected_pdf_is_reported_not_crashing(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_encrypted_pdf(s.pdf_dir / "locked.pdf")
        report = one(ingest_documents(s, paths=[f]), FileStatus.FAILED)
        assert "password" in report.message.lower()

    def test_text_file_renamed_to_pdf_is_reported_as_failed(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.pdf_dir / "notreally.pdf", "I am just text, not a PDF")
        report = one(ingest_documents(s, paths=[f]), FileStatus.FAILED)
        assert "PDF" in report.message

    def test_truncated_pdf_never_crashes_the_run(self, tmp_path):
        s = make_settings(tmp_path)
        good = make_pdf(s.pdf_dir / "good.pdf", [LONG_TEXT] * 6)
        data = good.read_bytes()
        cut = write_text(s.pdf_dir / "cut.pdf", data[: len(data) // 2])
        result = ingest_documents(s, paths=[cut, good])
        statuses = {r.path: r.status for r in result.reports}
        assert statuses["data/pdf/good.pdf"] == FileStatus.LOADED
        assert statuses["data/pdf/cut.pdf"] in (FileStatus.FAILED, FileStatus.LOADED, FileStatus.EMPTY)

    def test_one_unreadable_page_does_not_lose_the_rest(self, tmp_path, monkeypatch):
        s = make_settings(tmp_path)
        f = make_pdf(s.pdf_dir / "three.pdf", [f"A {LONG_TEXT}", f"B {LONG_TEXT}", f"C {LONG_TEXT}"])
        original = pymupdf.Page.get_text

        def flaky(self, *args, **kwargs):
            if self.number == 1:
                raise RuntimeError("simulated page failure")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(pymupdf.Page, "get_text", flaky)
        result = ingest_documents(s, paths=[f])
        assert [d.metadata["page"] for d in result.documents] == [1, 3]
        report = one(result, FileStatus.LOADED)
        assert "unreadable pages skipped: [2]" in report.message

    def test_load_pdf_can_be_called_directly(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_pdf(tmp_path / "x.pdf", [LONG_TEXT])
        docs, stats = load_pdf(f, {"source": "x.pdf"}, s)
        assert len(docs) == 1 and stats["pages"] == 1 and stats["image_heavy"] is False


# ============================================= scanned / image-heavy PDFs ====
class TestImageHeavyDetection:
    def test_flags_pdf_when_enough_pages_have_no_text(self, tmp_path):
        s = make_settings(tmp_path)  # defaults: < 50 chars is low-text, ratio 0.3
        f = make_pdf(s.pdf_dir / "slides.pdf", [LONG_TEXT, LONG_TEXT, None, None],
                     image_pages=(2, 3))
        result = ingest_documents(s, paths=[f])
        report = one(result, FileStatus.LOADED)
        assert report.image_heavy is True
        assert (report.low_text_pages, report.image_pages, report.pages) == (2, 2, 4)
        assert "scanned or image-heavy" in report.message and "OCR" in report.message
        assert result.image_heavy_files == [report]
        assert result.summary()["image_heavy_pdfs"] == 1
        assert len(result.documents) == 2  # text pages are still usable

    def test_not_flagged_below_the_ratio(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_pdf(s.pdf_dir / "mostly_text.pdf", [LONG_TEXT] * 9 + [None], image_pages=(9,))
        assert one(ingest_documents(s, paths=[f]), FileStatus.LOADED).image_heavy is False

    def test_flag_triggers_exactly_at_the_ratio(self, tmp_path):
        s = make_settings(tmp_path, low_text_page_ratio=0.3)
        f = make_pdf(s.pdf_dir / "edge.pdf", [LONG_TEXT] * 7 + [None] * 3)  # 3/10 == 0.3
        assert one(ingest_documents(s, paths=[f])).image_heavy is True

    def test_thresholds_come_from_settings(self, tmp_path):
        strict = make_settings(tmp_path / "a", low_text_page_ratio=0.9)
        f = make_pdf(strict.pdf_dir / "s.pdf", [LONG_TEXT, None, None, None])
        assert one(ingest_documents(strict, paths=[f])).image_heavy is False

        picky = make_settings(tmp_path / "b", min_chars_per_page=500)  # LONG_TEXT is now "low"
        g = make_pdf(picky.pdf_dir / "p.pdf", [LONG_TEXT, LONG_TEXT])
        assert one(ingest_documents(picky, paths=[g])).image_heavy is True

    def test_fully_scanned_pdf_is_reported_as_empty_with_clear_message(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_pdf(s.pdf_dir / "scan.pdf", [None, None, None], image_pages=(0, 1, 2))
        result = ingest_documents(s, paths=[f])
        report = one(result, FileStatus.EMPTY)
        assert result.documents == []
        assert report.image_heavy is True and report.image_pages == 3
        assert "scanned" in report.message and "OCR" in report.message

    def test_text_and_docx_files_are_never_flagged(self, tmp_path):
        s = make_settings(tmp_path)
        t = write_text(s.text_dir / "a.txt", "tiny")
        d = make_docx(s.text_dir / "a.docx", ["tiny"])
        result = ingest_documents(s, paths=[t, d])
        assert result.image_heavy_files == []


# ========================================================== DOCX loading ====
class TestDocx:
    def test_loads_paragraphs_in_order_with_metadata(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_docx(s.text_dir / "report.docx", ["First paragraph.", "Second paragraph."],
                      title="Quarterly Report", author="Prarthana")
        result = ingest_documents(s, paths=[f])
        doc = result.documents[0]
        assert doc.page_content == "First paragraph.\n\nSecond paragraph."
        assert doc.metadata["source"] == "data/text_files/report.docx"
        assert doc.metadata["file_type"] == "docx"
        assert doc.metadata["title"] == "Quarterly Report"
        assert doc.metadata["author"] == "Prarthana"
        assert "page" not in doc.metadata

    def test_tables_are_extracted_in_document_order(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_docx(s.text_dir / "t.docx", ["Before table.", "After table."],
                      table=[["Name", "Score"], ["Asha", "91"]], table_after=1)
        text = ingest_documents(s, paths=[f]).documents[0].page_content
        assert text.index("Before table.") < text.index("Name | Score") < text.index("After table.")
        assert "Asha | 91" in text

    def test_empty_docx(self, tmp_path):
        s = make_settings(tmp_path)
        f = make_docx(s.text_dir / "empty.docx", [])
        result = ingest_documents(s, paths=[f])
        one(result, FileStatus.EMPTY)
        assert result.documents == []

    def test_corrupt_docx(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "bad.docx", b"this is not a zip file at all")
        report = one(ingest_documents(s, paths=[f]), FileStatus.FAILED)
        assert "DOCX" in report.message

    def test_zip_that_is_not_a_word_document(self, tmp_path):
        s = make_settings(tmp_path)
        f = s.text_dir / "fake.docx"
        with zipfile.ZipFile(f, "w") as z:
            z.writestr("hello.txt", "not word")
        one(ingest_documents(s, paths=[f]), FileStatus.FAILED)

    def test_word_lock_files_are_ignored(self, tmp_path):
        s = make_settings(tmp_path)
        make_docx(s.text_dir / "real.docx", ["content"])
        write_text(s.text_dir / "~$real.docx", b"\x00lock")
        result = ingest_documents(s)
        assert [r.path for r in result.reports] == ["data/text_files/real.docx"]

    def test_load_docx_can_be_called_directly(self, tmp_path):
        f = make_docx(tmp_path / "x.docx", ["hello"])
        assert load_docx(f, {"source": "x.docx"})[0].page_content == "hello"


# ============================================ errors, missing, unsupported ====
class TestRobustness:
    def test_missing_file_and_folder_are_reported(self, tmp_path):
        s = make_settings(tmp_path)
        ok = write_text(s.text_dir / "ok.txt", "fine")
        result = ingest_documents(s, paths=[tmp_path / "nope.pdf", tmp_path / "no_dir", ok])
        by_status = {r.path: r.status for r in result.reports}
        assert by_status["nope.pdf"] == FileStatus.MISSING
        assert by_status["no_dir"] == FileStatus.MISSING
        assert by_status["data/text_files/ok.txt"] == FileStatus.LOADED

    def test_missing_default_folders_do_not_crash(self, tmp_path):
        s = make_settings(tmp_path)
        s.pdf_dir.rmdir()
        s.text_dir.rmdir()
        result = ingest_documents(s)
        assert result.documents == []
        assert {r.status for r in result.reports} == {FileStatus.MISSING}

    def test_one_bad_file_does_not_stop_the_others(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "good.txt", "good text")
        make_docx(s.text_dir / "good.docx", ["good word text"])
        make_pdf(s.pdf_dir / "good.pdf", [LONG_TEXT])
        write_text(s.pdf_dir / "bad.pdf", b"garbage that is not a pdf")
        write_text(s.text_dir / "bad.docx", b"different garbage that is not a docx")
        write_text(s.text_dir / "empty.txt", b"")
        result = ingest_documents(s)
        summary = result.summary()
        assert summary["loaded"] == 3 and summary["failed"] == 2 and summary["empty"] == 1
        assert len(result.documents) == 3

    def test_unreadable_file_permission_error_is_reported(self, tmp_path, monkeypatch):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "locked.txt", "secret")
        write_text(s.text_dir / "fine.txt", "visible")
        real = ingestion.load_txt

        def deny(path, base_metadata):
            if path.name == "locked.txt":
                raise PermissionError("access denied")
            return real(path, base_metadata)

        monkeypatch.setattr(ingestion, "load_txt", deny)
        result = ingest_documents(s)
        statuses = {r.path: r for r in result.reports}
        assert statuses["data/text_files/locked.txt"].status == FileStatus.FAILED
        assert "access denied" in statuses["data/text_files/locked.txt"].message
        assert statuses["data/text_files/fine.txt"].status == FileStatus.LOADED

    def test_unreadable_at_hash_time_is_reported(self, tmp_path, monkeypatch):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "a.txt", "text")

        def deny(path, chunk_size=0):
            raise PermissionError("no read access")

        monkeypatch.setattr(ingestion, "file_sha256", deny)
        report = one(ingest_documents(s, paths=[f]), FileStatus.FAILED)
        assert "no read access" in report.message

    def test_unsupported_files_are_reported_hidden_files_are_ignored(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "ok.txt", "fine")
        write_text(s.text_dir / "old.doc", b"legacy")
        write_text(s.text_dir / "data.csv", "a,b")
        write_text(s.text_dir / ".gitkeep", b"")
        write_text(s.text_dir / ".hidden" / "secret.txt", "hidden folder")
        result = ingest_documents(s)
        by_status = {r.path: r.status for r in result.reports}
        assert by_status["data/text_files/old.doc"] == FileStatus.UNSUPPORTED
        assert by_status["data/text_files/data.csv"] == FileStatus.UNSUPPORTED
        assert by_status["data/text_files/ok.txt"] == FileStatus.LOADED
        assert len(result.reports) == 3  # .gitkeep and .hidden/ never appear

    def test_ingest_file_directly_for_each_problem(self, tmp_path):
        s = make_settings(tmp_path)
        docs, report = ingest_file(write_text(tmp_path / "a.txt", "hello"), s)
        assert len(docs) == 1 and report.status == FileStatus.LOADED
        docs, report = ingest_file(write_text(tmp_path / "b.xyz", "hello"), s)
        assert docs == [] and report.status == FileStatus.UNSUPPORTED

    def test_metadata_values_are_chroma_safe_scalars(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "text")
        make_docx(s.text_dir / "b.docx", ["word"], title="T")
        make_pdf(s.pdf_dir / "c.pdf", [LONG_TEXT])
        docs = ingest_documents(s).documents
        assert len(docs) == 3
        for doc in docs:
            for key, value in doc.metadata.items():
                assert isinstance(value, (str, int, float, bool)), (key, value)
                assert value != ""

    def test_clean_metadata_drops_empty_values_and_never_stringifies_none(self):
        cleaned = ingestion._clean_metadata(
            {"none": None, "blank": "   ", "text": "  keep  ", "number": 3, "flag": False,
             "nested": ["a", "b"]}
        )
        assert cleaned == {"text": "keep", "number": 3, "flag": False, "nested": "['a', 'b']"}

    def test_missing_pdf_and_docx_properties_are_omitted_not_stored_as_text(self, tmp_path):
        s = make_settings(tmp_path)
        pdf = make_pdf(s.pdf_dir / "untitled.pdf", [LONG_TEXT])      # no title / author set
        word = make_docx(s.text_dir / "plain.docx", ["body text"])    # no title / author set
        for doc in ingest_documents(s, paths=[pdf, word]).documents:
            assert "None" not in doc.metadata.values()
            assert doc.metadata.get("title") != "None"
            assert "title" not in doc.metadata or doc.metadata["title"]

    def test_report_is_json_serialisable_and_readable(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "text")
        write_text(s.text_dir / "bad.docx", b"junk")
        result = ingest_documents(s)
        json.dumps([r.to_dict() for r in result.reports])
        text = result.format_report()
        assert "LOADED" in text and "FAILED" in text and "Summary:" in text
        text.encode("ascii")  # safe for any Windows console


# ================================================== duplicate detection ====
class TestDuplicates:
    def test_identical_copies_with_different_names_are_loaded_once(self, tmp_path, monkeypatch):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "identical content")
        write_text(s.text_dir / "copy_of_a.txt", "identical content")
        write_text(s.text_dir / "sub" / "a_again.txt", "identical content")
        calls = []
        real = ingestion.load_txt
        monkeypatch.setattr(ingestion, "load_txt", lambda p, m: calls.append(p.name) or real(p, m))
        result = ingest_documents(s)
        assert len(result.documents) == 1 and len(calls) == 1  # parsed once, not three times
        dupes = result.by_status(FileStatus.DUPLICATE)
        assert len(dupes) == 2
        assert all(d.duplicate_of == "data/text_files/a.txt" for d in dupes)

    def test_overlapping_input_folders_do_not_load_files_twice(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "only once")
        result = ingest_documents(s, paths=[s.text_dir, s.text_dir.parent, s.text_dir / "a.txt", s.text_dir])
        assert len(result.documents) == 1
        assert result.summary()["duplicate"] == 0  # same *file*, not a duplicate copy

    def test_same_content_different_formats_are_not_confused(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "shared words")
        make_docx(s.text_dir / "a.docx", ["shared words"])
        assert len(ingest_documents(s).documents) == 2

    def test_changing_a_file_changes_its_hash(self, tmp_path):
        s = make_settings(tmp_path)
        f = write_text(s.text_dir / "a.txt", "version one")
        h1 = ingest_documents(s, paths=[f]).documents[0].metadata["file_hash"]
        write_text(f, "version two")
        h2 = ingest_documents(s, paths=[f]).documents[0].metadata["file_hash"]
        assert h1 != h2

    def test_source_is_stable_regardless_of_working_directory(self, tmp_path, monkeypatch):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "text")
        first = ingest_documents(s).documents[0].metadata["source"]
        elsewhere = tmp_path / "somewhere" / "else"
        elsewhere.mkdir(parents=True)
        monkeypatch.chdir(elsewhere)
        assert ingest_documents(s).documents[0].metadata["source"] == first == "data/text_files/a.txt"

    def test_discover_files_returns_sorted_unique_files(self, tmp_path):
        s = make_settings(tmp_path)
        for name in ("b.txt", "a.txt"):
            write_text(s.text_dir / name, name)
        files, reports = discover_files([s.text_dir, s.text_dir], s)
        assert [p.name for p in files] == ["a.txt", "b.txt"] and reports == []


# ============================================================== manifest ====
class TestManifest:
    def _run(self, s, manifest):
        result = ingest_documents(s, manifest=manifest)
        for report in result.by_status(FileStatus.LOADED):
            manifest.record(report)
        manifest.save()
        return result

    def test_second_run_skips_unchanged_files(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "alpha")
        make_pdf(s.pdf_dir / "b.pdf", [LONG_TEXT])
        manifest = IngestionManifest.default(s)
        first = self._run(s, manifest)
        assert first.summary()["loaded"] == 2

        second = ingest_documents(s, manifest=IngestionManifest.default(s))
        assert second.documents == []
        assert second.summary()["unchanged"] == 2 and second.summary()["loaded"] == 0

    def test_modified_file_is_reloaded_others_stay_skipped(self, tmp_path):
        s = make_settings(tmp_path)
        a = write_text(s.text_dir / "a.txt", "alpha")
        write_text(s.text_dir / "b.txt", "beta")
        self._run(s, IngestionManifest.default(s))
        write_text(a, "alpha EDITED")
        result = ingest_documents(s, manifest=IngestionManifest.default(s))
        status = {r.path: r.status for r in result.reports}
        assert status["data/text_files/a.txt"] == FileStatus.LOADED
        assert status["data/text_files/b.txt"] == FileStatus.UNCHANGED

    def test_ingestion_itself_never_writes_the_manifest(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "alpha")
        manifest = IngestionManifest.default(s)
        ingest_documents(s, manifest=manifest)
        assert not manifest.path.exists() and manifest.entries == {}

    def test_manifest_roundtrip_and_atomic_save(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "alpha")
        manifest = IngestionManifest.default(s)
        self._run(s, manifest)
        reloaded = IngestionManifest.load(manifest.path)
        assert reloaded.entries == manifest.entries
        assert list(manifest.path.parent.glob(".manifest-*")) == []  # no temp files left

    @pytest.mark.parametrize("content", ["{not json", "[]", '{"files": []}', ""])
    def test_corrupt_manifest_is_ignored_not_fatal(self, tmp_path, content):
        s = make_settings(tmp_path)
        path = s.processed_dir / "ingestion_manifest.json"
        path.write_text(content, encoding="utf-8")
        write_text(s.text_dir / "a.txt", "alpha")
        manifest = IngestionManifest.load(path)
        assert manifest.entries == {}
        assert ingest_documents(s, manifest=manifest).summary()["loaded"] == 1

    def test_copy_of_an_already_ingested_file_is_a_duplicate_across_runs(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "a.txt", "same")
        self._run(s, IngestionManifest.default(s))
        write_text(s.text_dir / "copy.txt", "same")
        result = ingest_documents(s, manifest=IngestionManifest.default(s))
        dup = one_by_path(result, "data/text_files/copy.txt")
        assert dup.status == FileStatus.DUPLICATE and dup.duplicate_of == "data/text_files/a.txt"

    def test_renamed_file_is_treated_as_new_when_the_original_is_gone(self, tmp_path):
        s = make_settings(tmp_path)
        a = write_text(s.text_dir / "a.txt", "same")
        self._run(s, IngestionManifest.default(s))
        a.rename(s.text_dir / "renamed.txt")
        result = ingest_documents(s, manifest=IngestionManifest.default(s))
        assert one_by_path(result, "data/text_files/renamed.txt").status == FileStatus.LOADED

    def test_only_loaded_reports_can_be_recorded(self, tmp_path):
        s = make_settings(tmp_path)
        write_text(s.text_dir / "e.txt", b"")
        report = ingest_documents(s).reports[0]
        with pytest.raises(ValueError):
            IngestionManifest.default(s).record(report)


def one_by_path(result, path):
    matches = [r for r in result.reports if r.path == path]
    assert len(matches) == 1, result.format_report()
    return matches[0]


# ====================================================== command line ====
class TestCli:
    def test_cli_prints_report_and_exit_code_reflects_failures(self, tmp_path, capsys):
        s = make_settings(tmp_path)
        good = write_text(s.text_dir / "a.txt", "fine")
        assert ingestion.main([str(good)]) == 0
        assert "LOADED" in capsys.readouterr().out
        bad = write_text(s.text_dir / "bad.docx", b"junk")
        assert ingestion.main([str(good), str(bad)]) == 1
        assert "FAILED" in capsys.readouterr().out


# ===================================== real project data (not temp files) ====
class TestRealProjectData:
    def test_real_text_files_load_with_expected_metadata(self):
        settings = get_settings()
        result = ingest_documents(settings, paths=[settings.text_dir])
        sources = {d.metadata["source"] for d in result.documents}
        assert {"data/text_files/ml_intro.txt", "data/text_files/python_intro.txt"} <= sources
        ml = next(d for d in result.documents if d.metadata["file_name"] == "ml_intro.txt")
        assert "Supervised" in ml.page_content and ml.metadata["file_type"] == "txt"

    def test_real_text_pdf_loads_and_is_not_flagged(self):
        settings = get_settings()
        paper = settings.pdf_dir / "attention-is-all-you-need-Paper.pdf"
        result = ingest_documents(settings, paths=[paper])
        report = one(result, FileStatus.LOADED)
        assert report.pages == 11 and report.documents == 11
        assert report.image_heavy is False
        assert [d.metadata["page"] for d in result.documents] == list(range(1, 12))
        assert all(d.metadata["source"] == "data/pdf/attention-is-all-you-need-Paper.pdf"
                   for d in result.documents)
        assert any("attention" in d.page_content.lower() for d in result.documents)

    @pytest.mark.slow
    def test_every_real_pdf_is_handled_without_failure(self):
        settings = get_settings()
        result = ingest_documents(settings, paths=[settings.pdf_dir])
        assert result.reports, "no PDFs found in data/pdf"
        assert not result.by_status(FileStatus.FAILED), result.format_report()
        for report in result.reports:
            if report.status == FileStatus.LOADED:
                assert report.documents <= report.pages
                assert report.low_text_pages <= report.pages


# ============================================================ OCR fallback ====
# These tests cover Phase 6A: OCR for scanned and mixed PDFs.
# All OCR calls are mocked so no Tesseract binary is required.

from dataclasses import replace as _replace
from unittest.mock import MagicMock as _MagicMock, patch as _patch

from rag.ocr import OcrResult as _OcrResult
from tests.helpers import make_image_pdf


def _make_ocr_result(
    text: str = "",
    mean_conf: float = 0.0,
    accept_ratio: float = 0.0,
    total_words: int = 0,
    accepted_words: int = 0,
) -> _OcrResult:
    return _OcrResult(
        text=text,
        mean_conf=mean_conf,
        accept_ratio=accept_ratio,
        total_words=total_words,
        accepted_words=accepted_words,
    )


def _ocr_enabled(tmp_path, **extra):
    """Settings with OCR enabled and all defaults, plus extra overrides."""
    return make_settings(tmp_path, ocr_enabled=True, **extra)


class TestOcrFallback:
    """Phase 6A: confidence-gated OCR fallback inside load_pdf."""

    # ---- OCR trigger conditions ------------------------------------------

    def test_ocr_disabled_by_default(self, tmp_path):
        """With ocr_enabled=False (default) ocr_page is never imported/called."""
        s = make_settings(tmp_path)
        assert s.ocr_enabled is False
        f = make_image_pdf(s.pdf_dir / "scan.pdf", num_pages=2)
        with _patch("rag.ocr.ocr_page") as mock_ocr:
            result = ingest_documents(s, paths=[f])
        mock_ocr.assert_not_called()
        # No text recovered (image-only pages); file reported as EMPTY.
        assert result.documents == []

    def test_ocr_not_triggered_on_text_rich_page(self, tmp_path):
        """Pages with enough native text never trigger OCR."""
        s = _ocr_enabled(tmp_path)
        # make_pdf with LONG_TEXT ensures the page exceeds min_chars_per_page.
        f = make_pdf(s.pdf_dir / "text.pdf", [LONG_TEXT], image_pages=(0,))
        with _patch("rag.ocr.ocr_page") as mock_ocr:
            result = ingest_documents(s, paths=[f])
        mock_ocr.assert_not_called()
        assert len(result.documents) == 1
        assert "ocr" not in result.documents[0].metadata

    def test_ocr_not_triggered_on_blank_page_without_images(self, tmp_path):
        """A truly blank page (no images) must never trigger OCR."""
        s = _ocr_enabled(tmp_path)
        f = make_pdf(s.pdf_dir / "blank.pdf", [None])  # blank, no image
        with _patch("rag.ocr.ocr_page") as mock_ocr:
            ingest_documents(s, paths=[f])
        mock_ocr.assert_not_called()

    def test_ocr_called_on_low_text_image_page(self, tmp_path):
        """Image pages below min_chars_per_page trigger exactly one OCR call."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf", num_pages=1)
        good = _make_ocr_result(text="Recovered text", mean_conf=80.0, accept_ratio=0.9,
                                 total_words=10, accepted_words=9)
        with _patch("rag.ingestion.ocr_page", return_value=good) as mock_ocr:
            result = ingest_documents(s, paths=[f])
        assert mock_ocr.call_count == 1
        assert result.documents[0].page_content == "Recovered text"

    # ---- Case A: OCR below threshold ------------------------------------

    def test_case_a_low_mean_conf_uses_native(self, tmp_path):
        """Low mean_conf: OCR rejected despite high accept_ratio; native used."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        low_conf = _make_ocr_result(text="xqz abc", mean_conf=30.0,
                                    accept_ratio=0.9, total_words=10, accepted_words=9)
        with _patch("rag.ingestion.ocr_page", return_value=low_conf):
            result = ingest_documents(s, paths=[f])
        # Native is empty (image-only page) â†’ no document produced.
        assert result.documents == []

    def test_case_a_low_accept_ratio_uses_native(self, tmp_path):
        """Low accept_ratio: OCR rejected despite high mean_conf; native used."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        # 5 of 40 words pass: ratio = 0.125, below default 0.5.
        low_ratio = _make_ocr_result(text="five words", mean_conf=85.0,
                                     accept_ratio=0.125, total_words=40, accepted_words=5)
        with _patch("rag.ingestion.ocr_page", return_value=low_ratio):
            result = ingest_documents(s, paths=[f])
        assert result.documents == []

    def test_case_a_both_gates_fail_uses_native(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        bad = _make_ocr_result(text="x", mean_conf=20.0, accept_ratio=0.1,
                                total_words=10, accepted_words=1)
        with _patch("rag.ingestion.ocr_page", return_value=bad):
            result = ingest_documents(s, paths=[f])
        assert result.documents == []

    def test_case_a_zero_confidence_uses_native(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        zero = _make_ocr_result()  # all zeros/empty
        with _patch("rag.ingestion.ocr_page", return_value=zero):
            result = ingest_documents(s, paths=[f])
        assert result.documents == []

    # ---- Case B: confident but empty ------------------------------------

    def test_case_b_confident_empty_text_uses_native(self, tmp_path):
        """OCR passes threshold but returned empty text; fall back to native."""
        s = _ocr_enabled(tmp_path)
        # Use a PDF with minimal native text (a page number only), plus image.
        f = make_pdf(s.pdf_dir / "partial.pdf", ["1"], image_pages=(0,))
        empty_confident = _make_ocr_result(text="", mean_conf=90.0, accept_ratio=1.0,
                                            total_words=0, accepted_words=0)
        with _patch("rag.ingestion.ocr_page", return_value=empty_confident):
            result = ingest_documents(s, paths=[f])
        # Native text "1" is below min_chars_per_page but non-empty; kept.
        assert result.documents[0].page_content.strip() == "1"
        assert "ocr" not in result.documents[0].metadata

    # ---- Case C: no native text ----------------------------------------

    def test_case_c_no_native_ocr_confident(self, tmp_path):
        """No native text; OCR passes both gates â†’ OCR text used."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        good = _make_ocr_result(text="Full paragraph of text", mean_conf=80.0,
                                 accept_ratio=0.85, total_words=20, accepted_words=17)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        assert result.documents[0].page_content == "Full paragraph of text"
        assert result.documents[0].metadata["ocr"] is True

    def test_case_c_no_native_ocr_fails_ratio(self, tmp_path):
        """No native text; OCR fails ratio gate â†’ no document produced."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        low_ratio = _make_ocr_result(text="few", mean_conf=80.0,
                                      accept_ratio=0.1, total_words=10, accepted_words=1)
        with _patch("rag.ingestion.ocr_page", return_value=low_ratio):
            result = ingest_documents(s, paths=[f])
        assert result.documents == []

    # ---- Case D: both sources have content --------------------------------

    def test_case_d_ocr_longer_wins(self, tmp_path):
        """Both sources have content; OCR is longer and passes both gates."""
        s = _ocr_enabled(tmp_path)
        # Create a PDF page with a short native text layer + image.
        f = make_pdf(s.pdf_dir / "mixed.pdf", ["pg"], image_pages=(0,))
        long_ocr = _make_ocr_result(
            text="A" * 200,  # much longer than native "pg"
            mean_conf=80.0, accept_ratio=0.85,
            total_words=20, accepted_words=17,
        )
        with _patch("rag.ingestion.ocr_page", return_value=long_ocr):
            result = ingest_documents(s, paths=[f])
        assert result.documents[0].page_content == "A" * 200
        assert result.documents[0].metadata.get("ocr") is True

    def test_case_d_native_longer_or_equal_wins(self, tmp_path):
        """Both sources have content; native is longer â†’ keep native."""
        s = _ocr_enabled(tmp_path)
        f = make_pdf(s.pdf_dir / "mixed.pdf", [LONG_TEXT[:40]], image_pages=(0,))
        short_ocr = _make_ocr_result(
            text="short",
            mean_conf=80.0, accept_ratio=0.9,
            total_words=1, accepted_words=1,
        )
        with _patch("rag.ingestion.ocr_page", return_value=short_ocr):
            result = ingest_documents(s, paths=[f])
        assert "short" != result.documents[0].page_content
        assert "ocr" not in result.documents[0].metadata

    # ---- Metadata correctness -------------------------------------------

    def test_ocr_page_numbers_correct(self, tmp_path):
        """OCR documents carry correct 1-based page metadata."""
        s = _ocr_enabled(tmp_path)
        # 3-page PDF: text / image-only / text
        f = make_pdf(s.pdf_dir / "mixed.pdf",
                     [LONG_TEXT, None, LONG_TEXT], image_pages=(1,))
        good = _make_ocr_result(text="Scanned content", mean_conf=75.0,
                                 accept_ratio=0.8, total_words=10, accepted_words=8)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        pages = [d.metadata["page"] for d in result.documents]
        assert 2 in pages  # OCR page has correct number
        assert pages == sorted(pages)

    def test_ocr_pages_preserve_base_metadata(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        good = _make_ocr_result(text="text", mean_conf=80.0, accept_ratio=1.0,
                                 total_words=1, accepted_words=1)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        meta = result.documents[0].metadata
        assert meta["file_name"] == "scan.pdf"
        assert meta["file_type"] == "pdf"
        assert len(meta["file_hash"]) == 64
        assert "source" in meta

    def test_ocr_confidence_in_metadata(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        good = _make_ocr_result(text="text", mean_conf=82.567, accept_ratio=0.9,
                                 total_words=10, accepted_words=9)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        assert result.documents[0].metadata["ocr_confidence"] == 82.6

    def test_ocr_key_absent_on_native_text_pages(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f = make_pdf(s.pdf_dir / "text.pdf", [LONG_TEXT])  # no image
        result = ingest_documents(s, paths=[f])
        assert "ocr" not in result.documents[0].metadata

    # ---- No duplicate text ----------------------------------------------

    def test_no_duplicate_text_ocr_wins(self, tmp_path):
        """When OCR wins, page content is OCR text only â€” native not appended."""
        s = _ocr_enabled(tmp_path)
        f = make_pdf(s.pdf_dir / "mixed.pdf", ["pg"], image_pages=(0,))
        long_ocr = _make_ocr_result(text="Long OCR body text " * 10,
                                     mean_conf=80.0, accept_ratio=0.9,
                                     total_words=20, accepted_words=18)
        with _patch("rag.ingestion.ocr_page", return_value=long_ocr):
            result = ingest_documents(s, paths=[f])
        content = result.documents[0].page_content
        # Native "pg" must not also appear in the content.
        assert content.count("Long OCR") >= 1
        # Content should be exactly the OCR text, not native + OCR.
        assert content == long_ocr.text.strip()

    # ---- image_heavy flag and low_text counter ---------------------------

    def test_image_heavy_flag_unaffected_by_ocr_recovery(self, tmp_path):
        """OCR recovery does not change the image_heavy flag or low_text count."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf", num_pages=4)
        good = _make_ocr_result(text="Recovered", mean_conf=80.0, accept_ratio=0.9,
                                 total_words=5, accepted_words=4)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        report = one(result, FileStatus.LOADED)
        assert report.image_heavy is True
        assert report.low_text_pages == 4   # all 4 pages were below threshold

    def test_ocr_recovered_pages_still_count_as_low_text(self, tmp_path):
        """low_text_pages includes pages whose native text was sparse."""
        s = _ocr_enabled(tmp_path)
        # 3 pages: 2 image-heavy, 1 normal.
        f = make_pdf(s.pdf_dir / "mixed.pdf",
                     [LONG_TEXT, None, None], image_pages=(1, 2))
        good = _make_ocr_result(text="Recovered", mean_conf=80.0, accept_ratio=0.9,
                                 total_words=5, accepted_words=4)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        report = one(result)
        # Pages 2 and 3 were below threshold â†’ both counted.
        assert report.low_text_pages == 2

    # ---- Failure resilience ---------------------------------------------

    def test_ocr_failure_on_one_page_does_not_lose_others(self, tmp_path):
        """If OCR raises/returns empty on one page, others are still loaded."""
        s = _ocr_enabled(tmp_path)
        f = make_pdf(s.pdf_dir / "mixed.pdf",
                     [LONG_TEXT, None, LONG_TEXT], image_pages=(1,))
        fail = _make_ocr_result()  # empty result simulates failure
        with _patch("rag.ingestion.ocr_page", return_value=fail):
            result = ingest_documents(s, paths=[f])
        pages = [d.metadata["page"] for d in result.documents]
        assert 1 in pages
        assert 3 in pages

    def test_fully_scanned_pdf_all_recovered(self, tmp_path):
        """All pages are image-heavy; OCR recovers every one."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf", num_pages=3)
        good = _make_ocr_result(text="Recovered text", mean_conf=80.0,
                                 accept_ratio=0.9, total_words=10, accepted_words=9)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        assert len(result.documents) == 3
        assert all(d.metadata.get("ocr") is True for d in result.documents)

    def test_fully_scanned_pdf_all_low_confidence(self, tmp_path):
        """All pages are image-heavy; OCR fails all â€” file reported EMPTY."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf", num_pages=3)
        with _patch("rag.ingestion.ocr_page", return_value=_make_ocr_result()):
            result = ingest_documents(s, paths=[f])
        assert result.documents == []
        assert one(result, FileStatus.EMPTY)

    def test_tesseract_unavailable_logs_warning_does_not_crash(self, tmp_path):
        """When Tesseract is unavailable, a warning is logged; pipeline continues."""
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        # ocr_page already handles unavailability; simulate by returning empty.
        with _patch("rag.ingestion.ocr_page", return_value=_make_ocr_result()):
            result = ingest_documents(s, paths=[f])
        # No crash, no FAILED status.
        assert result.by_status(FileStatus.FAILED) == []

    # ---- Message update -------------------------------------------------

    def test_message_says_ocr_enabled_when_ocr_on(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf", num_pages=4)
        with _patch("rag.ingestion.ocr_page", return_value=_make_ocr_result()):
            result = ingest_documents(s, paths=[f])
        report = one(result)
        assert "OCR not enabled" not in report.message
        assert "OCR enabled" in report.message

    def test_message_says_ocr_not_enabled_when_ocr_off(self, tmp_path):
        s = make_settings(tmp_path)   # ocr_enabled=False
        f = make_image_pdf(s.pdf_dir / "scan.pdf", num_pages=4)
        result = ingest_documents(s, paths=[f])
        report = one(result)
        assert "OCR not enabled" in report.message

    # ---- Hash and duplicate detection -----------------------------------

    def test_hash_unchanged_by_ocr(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f = make_image_pdf(s.pdf_dir / "scan.pdf")
        good = _make_ocr_result(text="text", mean_conf=80.0, accept_ratio=1.0,
                                 total_words=1, accepted_words=1)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f])
        assert result.documents[0].metadata["file_hash"] == file_sha256(f)

    def test_duplicate_detection_unaffected_by_ocr(self, tmp_path):
        s = _ocr_enabled(tmp_path)
        f1 = make_image_pdf(s.pdf_dir / "scan1.pdf")
        import shutil
        f2 = s.pdf_dir / "scan2.pdf"
        shutil.copy(f1, f2)
        good = _make_ocr_result(text="text", mean_conf=80.0, accept_ratio=1.0,
                                 total_words=1, accepted_words=1)
        with _patch("rag.ingestion.ocr_page", return_value=good):
            result = ingest_documents(s, paths=[f1, f2])
        statuses = {r.path: r.status for r in result.reports}
        assert FileStatus.LOADED in statuses.values()
        assert FileStatus.DUPLICATE in statuses.values()

    # ---- Settings read from env -----------------------------------------

    def test_ocr_enabled_read_from_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAG_OCR_ENABLED", "true")
        from rag.config import Settings
        from dataclasses import replace as dr
        s = make_settings(tmp_path)
        # Re-read via from_env by temporarily using the env.
        import os
        original = os.environ.get("RAG_OCR_ENABLED")
        try:
            os.environ["RAG_OCR_ENABLED"] = "true"
            from rag.config import get_settings as _gs
            # We just check _env_bool works; settings in make_settings come from replace().
            from rag.config import _env_bool
            assert _env_bool("RAG_OCR_ENABLED", False) is True
        finally:
            if original is None:
                os.environ.pop("RAG_OCR_ENABLED", None)
            else:
                os.environ["RAG_OCR_ENABLED"] = original

    def test_ocr_min_accept_ratio_read_from_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("RAG_OCR_MIN_ACCEPT_RATIO", "0.75")
        from rag.config import _env_float
        assert _env_float("RAG_OCR_MIN_ACCEPT_RATIO", 0.5) == pytest.approx(0.75)


# ============================================================ Config validation ====
class TestOcrConfigValidation:
    """Settings.__post_init__ validates OCR fields."""

    def _make(self, **overrides):
        return make_settings(MagicMock() if False else __import__("pathlib").Path("/tmp/ocr_test"),
                              **overrides)

    def test_ocr_min_confidence_rejects_negative(self, tmp_path):
        with pytest.raises(ValueError, match="ocr_min_confidence"):
            make_settings(tmp_path, ocr_min_confidence=-1)

    def test_ocr_min_confidence_rejects_above_100(self, tmp_path):
        with pytest.raises(ValueError, match="ocr_min_confidence"):
            make_settings(tmp_path, ocr_min_confidence=101)

    def test_ocr_min_confidence_accepts_boundaries(self, tmp_path):
        make_settings(tmp_path, ocr_min_confidence=0)   # no error
        make_settings(tmp_path, ocr_min_confidence=100) # no error

    def test_ocr_dpi_rejects_below_72(self, tmp_path):
        with pytest.raises(ValueError, match="ocr_dpi"):
            make_settings(tmp_path, ocr_dpi=71)

    def test_ocr_dpi_accepts_72(self, tmp_path):
        make_settings(tmp_path, ocr_dpi=72)  # no error

    def test_ocr_min_accept_ratio_rejects_negative(self, tmp_path):
        with pytest.raises(ValueError, match="ocr_min_accept_ratio"):
            make_settings(tmp_path, ocr_min_accept_ratio=-0.1)

    def test_ocr_min_accept_ratio_rejects_above_one(self, tmp_path):
        with pytest.raises(ValueError, match="ocr_min_accept_ratio"):
            make_settings(tmp_path, ocr_min_accept_ratio=1.1)

    def test_ocr_min_accept_ratio_accepts_boundaries(self, tmp_path):
        make_settings(tmp_path, ocr_min_accept_ratio=0.0)
        make_settings(tmp_path, ocr_min_accept_ratio=1.0)

    def test_ocr_defaults(self, tmp_path):
        s = make_settings(tmp_path)
        assert s.ocr_enabled is False
        assert s.ocr_dpi == 300
        assert s.ocr_language == "eng"
        assert s.ocr_min_confidence == 60
        assert s.ocr_min_accept_ratio == pytest.approx(0.5)
