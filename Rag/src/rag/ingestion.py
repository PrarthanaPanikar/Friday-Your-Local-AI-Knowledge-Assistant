"""Stage A - document ingestion.

Reads PDF, TXT and DOCX files from the configured folders and returns
LangChain ``Document`` objects together with a per-file report.

What this module does
---------------------
* Finds supported files (each real file is visited once, even if the input
  folders overlap).
* Fingerprints every file with SHA-256, so identical copies are detected by
  *content*, not by name.
* Extracts text and keeps metadata: ``source``, ``file_name``, ``file_type``,
  ``file_hash`` and, for PDFs, ``page`` (1-based) and ``total_pages``.
* Never crashes the whole run because of one bad file. Missing, empty,
  corrupt, password-protected and unreadable files are *reported* and skipped.
* Flags scanned / image-heavy PDFs using ``Settings.min_chars_per_page`` and
  ``Settings.low_text_page_ratio``. OCR itself is out of scope.

What it deliberately does NOT do
--------------------------------
Text cleaning (Stage B), chunking (Stage C), embeddings (Stage D) and the
vector database (Stage E). The text returned here is the raw extracted text.

Command line::

    uv run python -m rag.ingestion               # scan the configured folders
    uv run python -m rag.ingestion some/file.pdf # scan specific files / folders
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import logging
import os
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable, Sequence

import pymupdf
from docx import Document as DocxDocument
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from langchain_core.documents import Document

from rag.config import Settings, get_settings
from rag.utils import relative_posix_path, setup_logging

# ocr_page is imported lazily at module level so tests can patch
# ``rag.ingestion.ocr_page`` without having pytesseract installed.
# The actual import of pytesseract/Pillow is deferred inside ocr.py itself.
try:
    from rag.ocr import ocr_page as ocr_page  # re-exported for patching
except Exception:  # pragma: no cover
    ocr_page = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
MANIFEST_FILENAME = "ingestion_manifest.json"


# --------------------------------------------------------------------------- #
# Result types
# --------------------------------------------------------------------------- #
class FileStatus(StrEnum):
    """What happened to one file."""

    LOADED = "loaded"            # text extracted, documents produced
    EMPTY = "empty"              # readable, but no text (0 bytes, blank, scanned...)
    FAILED = "failed"            # corrupt, password-protected, unreadable, ...
    DUPLICATE = "duplicate"      # same content as another file already handled
    UNCHANGED = "unchanged"      # manifest says this exact file was already ingested
    UNSUPPORTED = "unsupported"  # file type we do not read
    MISSING = "missing"          # a requested path does not exist


class DocumentReadError(Exception):
    """A file could not be read for a known, explainable reason."""


@dataclass
class FileReport:
    """Outcome for a single file (one row of the ingestion report)."""

    path: str                              # project-relative, forward slashes
    file_type: str                         # "pdf", "txt", "docx", or the extension
    status: FileStatus
    message: str = ""
    file_hash: str | None = None           # SHA-256 of the file content
    documents: int = 0                     # Documents produced from this file
    characters: int = 0
    pages: int | None = None               # PDF only
    low_text_pages: int | None = None      # PDF only
    image_pages: int | None = None         # PDF only: pages containing images
    image_heavy: bool = False              # PDF only: scanned / image-based
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = dict(self.__dict__)
        data["status"] = self.status.value
        return data


@dataclass
class IngestionResult:
    """Everything produced by one ingestion run."""

    documents: list[Document] = field(default_factory=list)
    reports: list[FileReport] = field(default_factory=list)

    def by_status(self, status: FileStatus) -> list[FileReport]:
        return [r for r in self.reports if r.status == status]

    @property
    def image_heavy_files(self) -> list[FileReport]:
        return [r for r in self.reports if r.image_heavy]

    def summary(self) -> dict[str, int]:
        counts = Counter(r.status.value for r in self.reports)
        out = {status.value: counts.get(status.value, 0) for status in FileStatus}
        out["documents"] = len(self.documents)
        out["image_heavy_pdfs"] = len(self.image_heavy_files)
        return out

    def format_report(self) -> str:
        """Human-readable, ASCII-only report (safe for any Windows console)."""
        lines = [f"{'STATUS':<12}{'TYPE':<6}{'DOCS':>5}  FILE"]
        for r in self.reports:
            lines.append(f"{r.status.value.upper():<12}{r.file_type:<6}{r.documents:>5}  {r.path}")
            if r.message:
                lines.append(f"{'':<23}-> {r.message}")
        s = self.summary()
        lines.append("")
        lines.append(
            "Summary: "
            + ", ".join(f"{s[k]} {k}" for k in (e.value for e in FileStatus) if s[k])
            + f" | {s['documents']} documents"
            + (f" | {s['image_heavy_pdfs']} image-heavy PDF(s)" if s["image_heavy_pdfs"] else "")
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Hashing and metadata helpers
# --------------------------------------------------------------------------- #
def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """SHA-256 of a file's bytes, read in chunks so large PDFs use little memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep only simple values (str/int/float/bool).

    ChromaDB (Stage E) rejects ``None`` and nested values in metadata, so we
    enforce that here, at the source, instead of fixing it later.
    """
    cleaned: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, str):
            value = value.strip()
            if not value:
                continue
        elif not isinstance(value, (int, float, bool)):
            value = str(value)
        cleaned[key] = value
    return cleaned


def _base_metadata(path: Path, file_hash: str, settings: Settings) -> dict[str, Any]:
    return {
        "source": relative_posix_path(path, settings.project_root),
        "file_name": path.name,
        "file_type": path.suffix.lower().lstrip("."),
        "file_hash": file_hash,
    }


# --------------------------------------------------------------------------- #
# Format loaders (each one is independently callable and testable)
# --------------------------------------------------------------------------- #
def _decode_text(raw: bytes) -> tuple[str, str]:
    """Decode bytes to text, returning ``(text, encoding_used)``.

    Order: BOM-marked UTF-16/32, then UTF-8 (BOM allowed), then Windows-1252
    (typical for old Notepad files), then Latin-1 which can decode any byte.
    """
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return raw.decode("utf-32"), "utf-32"
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16"), "utf-16"
    if b"\x00" in raw[:8192]:
        raise DocumentReadError("file looks binary (contains NUL bytes), not a text file")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1"), "latin-1"


def load_txt(path: str | Path, base_metadata: dict[str, Any]) -> list[Document]:
    """Load a text file as one Document (empty list if it has no text)."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DocumentReadError(f"cannot read file: {exc}") from exc
    text, encoding = _decode_text(raw)
    if not text.strip():
        return []
    metadata = _clean_metadata({**base_metadata, "encoding": encoding})
    return [Document(page_content=text, metadata=metadata)]


def _docx_table_text(table: DocxTable) -> str:
    """Flatten a Word table to lines of ``cell | cell | cell``."""
    lines: list[str] = []
    for row in table.rows:
        seen_cells: set[int] = set()
        cells: list[str] = []
        for cell in row.cells:
            if id(cell._tc) in seen_cells:   # merged cells repeat; keep one copy
                continue
            seen_cells.add(id(cell._tc))
            value = " ".join(cell.text.split())
            if value:
                cells.append(value)
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def load_docx(path: str | Path, base_metadata: dict[str, Any]) -> list[Document]:
    """Load a DOCX as one Document, keeping paragraphs and tables in document order.

    Paragraphs are separated by a blank line so Stage B/C can still see
    paragraph boundaries. Headers, footers, footnotes and text boxes are not
    extracted (see README "Known limitations").
    """
    try:
        word_doc = DocxDocument(str(path))
    except Exception as exc:  # BadZipFile, PackageNotFoundError, KeyError, ...
        raise DocumentReadError(
            f"cannot open DOCX (corrupt or not a Word document): {type(exc).__name__}: {exc}"
        ) from exc

    blocks: list[str] = []
    for child in word_doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = DocxParagraph(child, word_doc).text.strip()
        elif tag == "tbl":
            text = _docx_table_text(DocxTable(child, word_doc))
        else:
            continue
        if text:
            blocks.append(text)

    if not blocks:
        return []

    extra: dict[str, Any] = {}
    try:
        props = word_doc.core_properties
        extra = {"title": props.title, "author": props.author}
    except Exception:  # unusual property parts must never block ingestion
        logger.debug("could not read DOCX core properties for %s", path, exc_info=True)

    metadata = _clean_metadata({**base_metadata, **extra})
    return [Document(page_content="\n\n".join(blocks), metadata=metadata)]


def load_pdf(
    path: str | Path,
    base_metadata: dict[str, Any],
    settings: Settings,
) -> tuple[list[Document], dict[str, Any]]:
    """Load a PDF as one Document per page that has text.

    Returns ``(documents, stats)``. ``stats`` holds ``pages``, ``low_text_pages``,
    ``image_pages``, ``unreadable_pages`` and ``image_heavy``.

    * ``page`` metadata is **1-based** (the number a reader sees), unlike
      LangChain's PyPDFLoader which is 0-based.
    * A page whose text cannot be extracted is logged and skipped; the rest of
      the file is still loaded.
    * A page is "low text" if it has fewer than ``settings.min_chars_per_page``
      characters. If the share of low-text pages reaches
      ``settings.low_text_page_ratio`` the PDF is flagged ``image_heavy``.
    """
    try:
        pdf = pymupdf.open(str(path), filetype="pdf")
    except Exception as exc:
        raise DocumentReadError(
            f"cannot open PDF (corrupt or not a PDF): {type(exc).__name__}: {exc}"
        ) from exc

    with pdf:
        if pdf.needs_pass:
            raise DocumentReadError("PDF is password-protected")
        try:
            total_pages = pdf.page_count
            pdf_meta = pdf.metadata or {}
        except Exception as exc:
            raise DocumentReadError(f"cannot read PDF structure: {exc}") from exc

        shared = {**base_metadata, "total_pages": total_pages,
                  "title": pdf_meta.get("title"), "author": pdf_meta.get("author")}

        documents: list[Document] = []
        low_text = image_pages = 0
        unreadable: list[int] = []
        for index in range(total_pages):
            try:
                page = pdf[index]
                text = page.get_text("text") or ""
                has_images = bool(page.get_images(full=False))
            except Exception as exc:
                logger.warning("%s: page %d unreadable (%s)", base_metadata["source"], index + 1, exc)
                unreadable.append(index + 1)
                low_text += 1
                continue
            if has_images:
                image_pages += 1
            if len(text.strip()) < settings.min_chars_per_page:
                low_text += 1
                # OCR fallback: attempt to recover text from the rendered page
                # image.  Triggered only when:
                #   (a) OCR is enabled,
                #   (b) the page contains embedded images (scanned content), and
                #   (c) the native text layer is below the minimum threshold.
                if settings.ocr_enabled and has_images:
                    ocr_result = ocr_page(
                        page,
                        settings.ocr_dpi,
                        settings.ocr_language,
                        settings.ocr_min_confidence,
                    )
                    meets_threshold = (
                        ocr_result.mean_conf >= settings.ocr_min_confidence
                        and ocr_result.accept_ratio >= settings.ocr_min_accept_ratio
                    )
                    if meets_threshold:
                        native = text.strip()
                        ocr_text = ocr_result.text.strip()
                        if not native:
                            # Case C: no native text; OCR is the only source.
                            final_text = ocr_text
                            ocr_won = bool(ocr_text)
                        elif len(ocr_text) > len(native):
                            # Case D: OCR recovered substantially more content.
                            final_text = ocr_text
                            ocr_won = True
                        else:
                            # Case D: native text is equal or longer; keep it.
                            final_text = native
                            ocr_won = False
                    else:
                        # Case A/B: OCR unreliable or empty; fall back to native.
                        final_text = text.strip()
                        ocr_won = False
                        ocr_result = None  # type: ignore[assignment]
                else:
                    final_text = text.strip()
                    ocr_won = False
                    ocr_result = None  # type: ignore[assignment]
            else:
                # Page has sufficient native text; never OCR.
                final_text = text.strip()
                ocr_won = False
                ocr_result = None  # type: ignore[assignment]

            if final_text:
                page_meta: dict[str, Any] = {**shared, "page": index + 1}
                if ocr_won and ocr_result is not None:
                    page_meta["ocr"] = True
                    page_meta["ocr_confidence"] = round(ocr_result.mean_conf, 1)
                documents.append(
                    Document(
                        page_content=final_text,
                        metadata=_clean_metadata(page_meta),
                    )
                )

    image_heavy = total_pages > 0 and (low_text / total_pages) >= settings.low_text_page_ratio
    stats = {
        "pages": total_pages,
        "low_text_pages": low_text,
        "image_pages": image_pages,
        "unreadable_pages": unreadable,
        "image_heavy": image_heavy,
    }
    return documents, stats


# --------------------------------------------------------------------------- #
# Manifest: remembers which exact files were already ingested
# --------------------------------------------------------------------------- #
class IngestionManifest:
    """JSON record of ``source path -> content hash`` for already-ingested files.

    Ingestion only *reads* the manifest. The caller writes to it (``record`` +
    ``save``) after the documents were successfully indexed (Stage E), so a
    crash between loading and indexing can never mark a file as done.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: dict[str, dict[str, Any]] = {}

    @classmethod
    def default(cls, settings: Settings) -> "IngestionManifest":
        return cls.load(settings.processed_dir / MANIFEST_FILENAME)

    @classmethod
    def load(cls, path: str | Path) -> "IngestionManifest":
        manifest = cls(Path(path))
        if not manifest.path.is_file():
            return manifest
        try:
            data = json.loads(manifest.path.read_text(encoding="utf-8"))
            entries = data["files"]
            if not isinstance(entries, dict):
                raise TypeError("'files' must be an object")
            manifest.entries = entries
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring unreadable manifest %s (%s); starting empty", path, exc)
        return manifest

    def is_unchanged(self, source: str, file_hash: str) -> bool:
        entry = self.entries.get(source)
        return bool(entry) and entry.get("file_hash") == file_hash

    def source_for_hash(self, file_hash: str) -> str | None:
        for source, entry in self.entries.items():
            if entry.get("file_hash") == file_hash:
                return source
        return None

    def record(self, report: FileReport) -> None:
        if report.status not in (FileStatus.LOADED, FileStatus.UNCHANGED) or not report.file_hash:
            raise ValueError(f"Only loaded files can be recorded (got {report.status.value})")
        if report.status is FileStatus.UNCHANGED:
            return
        self.entries[report.path] = {
            "file_hash": report.file_hash,
            "file_type": report.file_type,
            "documents": report.documents,
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    def forget(self, source: str) -> None:
        self.entries.pop(source, None)

    def save(self) -> None:
        """Write atomically: a crash mid-write cannot leave a half-written file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            {"version": MANIFEST_VERSION, "files": self.entries}, indent=2, sort_keys=True
        )
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, prefix=".manifest-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, self.path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def _is_ignored(relative_parts: Sequence[str]) -> bool:
    """Hidden files/folders and Word's ``~$owner`` lock files are never documents."""
    return any(part.startswith(".") for part in relative_parts) or relative_parts[-1].startswith("~$")


def discover_files(
    paths: Iterable[str | Path],
    settings: Settings,
) -> tuple[list[Path], list[FileReport]]:
    """Expand files/folders into a sorted list of unique supported files.

    Relative inputs are resolved against the project root (not the working
    directory). Problems (missing paths, unsupported types) become reports.
    """
    reports: list[FileReport] = []
    found: dict[Path, Path] = {}  # resolved path -> path as given (dedupes overlapping folders)
    extensions = {e.lower() for e in settings.supported_extensions}

    def rel(p: Path) -> str:
        return relative_posix_path(p, settings.project_root)

    for raw in paths:
        target = Path(raw).expanduser()
        if not target.is_absolute():
            target = settings.project_root / target
        if not target.exists():
            reports.append(FileReport(rel(target), "?", FileStatus.MISSING, "path does not exist"))
            logger.warning("Path does not exist: %s", target)
            continue
        if target.is_file():
            candidates = [target]
        else:
            candidates = [
                p for p in target.rglob("*")
                if p.is_file() and not _is_ignored(p.relative_to(target).parts)
            ]
        for candidate in candidates:
            if candidate.name.startswith("~$"):
                continue
            suffix = candidate.suffix.lower()
            if suffix in extensions:
                found.setdefault(candidate.resolve(), candidate)
            else:
                key = candidate.resolve()
                if key not in found:
                    found[key] = candidate  # reported as UNSUPPORTED later, once
    files = sorted(found.values(), key=lambda p: rel(p))
    return files, reports


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def ingest_file(
    path: str | Path,
    settings: Settings | None = None,
    file_hash: str | None = None,
) -> tuple[list[Document], FileReport]:
    """Load one file. Never raises for problems with the file itself."""
    settings = settings or get_settings()
    path = Path(path)
    source = relative_posix_path(path, settings.project_root)
    suffix = path.suffix.lower()
    file_type = suffix.lstrip(".") or "?"

    if suffix not in {e.lower() for e in settings.supported_extensions}:
        return [], FileReport(source, file_type, FileStatus.UNSUPPORTED,
                              f"unsupported file type '{suffix or 'none'}'")
    try:
        if path.stat().st_size == 0:
            return [], FileReport(source, file_type, FileStatus.EMPTY, "file is empty (0 bytes)")
        file_hash = file_hash or file_sha256(path)
    except OSError as exc:
        logger.warning("Cannot read %s: %s", source, exc)
        return [], FileReport(source, file_type, FileStatus.FAILED, f"cannot read file: {exc}")

    report = FileReport(source, file_type, FileStatus.LOADED, file_hash=file_hash)
    base = _base_metadata(path, file_hash, settings)
    try:
        if suffix == ".pdf":
            documents, stats = load_pdf(path, base, settings)
            report.pages = stats["pages"]
            report.low_text_pages = stats["low_text_pages"]
            report.image_pages = stats["image_pages"]
            report.image_heavy = stats["image_heavy"]
            notes = []
            if stats["image_heavy"]:
                ocr_note = "OCR enabled" if settings.ocr_enabled else "OCR not enabled"
                notes.append(
                    f"scanned or image-heavy: {stats['low_text_pages']}/{stats['pages']} pages "
                    f"have < {settings.min_chars_per_page} characters of text ({ocr_note})"
                )
            if stats["unreadable_pages"]:
                notes.append(f"unreadable pages skipped: {stats['unreadable_pages']}")
            report.message = "; ".join(notes)
        elif suffix == ".docx":
            documents = load_docx(path, base)
        else:
            documents = load_txt(path, base)
    except DocumentReadError as exc:
        logger.warning("Failed to read %s: %s", source, exc)
        report.status, report.message = FileStatus.FAILED, str(exc)
        return [], report
    except Exception as exc:  # last line of defence: one bad file must not stop the run
        logger.warning("Unexpected error reading %s: %s: %s", source, type(exc).__name__, exc)
        logger.debug("Traceback for %s", source, exc_info=True)
        report.status = FileStatus.FAILED
        report.message = f"unexpected error: {type(exc).__name__}: {exc}"
        return [], report

    report.documents = len(documents)
    report.characters = sum(len(d.page_content) for d in documents)
    if not documents:
        report.status = FileStatus.EMPTY
        if report.image_heavy:
            ocr_note = "OCR enabled" if settings.ocr_enabled else "OCR not enabled"
            report.message = (
                f"no extractable text; likely a scanned/image-only PDF ({ocr_note}). "
                + report.message
            ).strip()
        else:
            report.message = report.message or "no text content found"
    elif report.image_heavy:
        logger.warning("%s: %s", source, report.message)
    return documents, report


def ingest_documents(
    settings: Settings | None = None,
    paths: Iterable[str | Path] | None = None,
    manifest: IngestionManifest | None = None,
) -> IngestionResult:
    """Ingest every supported file under ``paths`` (default: configured folders).

    * Each real file is processed once, even if folders overlap.
    * Files with identical content are loaded once; copies are reported as
      ``DUPLICATE`` (and not parsed again).
    * If a ``manifest`` is given, files already recorded with the same hash are
      reported as ``UNCHANGED`` and skipped. A file whose content changed is
      loaded again (and the caller decides what to do with its old chunks).
    """
    settings = settings or get_settings()
    targets = list(paths) if paths is not None else list(settings.input_dirs)
    files, reports = discover_files(targets, settings)
    result = IngestionResult(reports=reports)

    handled_hashes: dict[str, str] = {}  # file hash -> source of first file with that content
    for path in files:
        source = relative_posix_path(path, settings.project_root)
        suffix = path.suffix.lower()
        if suffix not in {e.lower() for e in settings.supported_extensions}:
            result.reports.append(FileReport(
                source, suffix.lstrip(".") or "?", FileStatus.UNSUPPORTED,
                f"unsupported file type '{suffix or 'none'}'"))
            continue
        try:
            if path.stat().st_size == 0:
                result.reports.append(FileReport(
                    source, suffix.lstrip("."), FileStatus.EMPTY, "file is empty (0 bytes)"))
                continue
            file_hash = file_sha256(path)
        except OSError as exc:
            logger.warning("Cannot read %s: %s", source, exc)
            result.reports.append(FileReport(
                source, suffix.lstrip("."), FileStatus.FAILED, f"cannot read file: {exc}"))
            continue

        if manifest is not None and manifest.is_unchanged(source, file_hash):
            result.reports.append(FileReport(
                source, suffix.lstrip("."), FileStatus.UNCHANGED,
                "already ingested (same content hash in manifest)", file_hash=file_hash))
            handled_hashes.setdefault(file_hash, source)
            continue

        original = handled_hashes.get(file_hash)
        if original is None and manifest is not None:
            known = manifest.source_for_hash(file_hash)
            # Only a duplicate if the earlier copy still exists; after a rename
            # the old path is gone and this file is the new home of the content.
            if known and known != source and (settings.project_root / known).is_file():
                original = known
        if original is not None:
            result.reports.append(FileReport(
                source, suffix.lstrip("."), FileStatus.DUPLICATE,
                f"identical content to {original}", file_hash=file_hash, duplicate_of=original))
            continue
        handled_hashes[file_hash] = source

        documents, report = ingest_file(path, settings, file_hash=file_hash)
        result.documents.extend(documents)
        result.reports.append(report)

    result.reports.sort(key=lambda r: (r.path, r.status.value))
    logger.info("Ingestion finished: %s", result.summary())
    return result


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag.ingestion",
        description="Load documents and print an ingestion report (nothing is written).",
    )
    parser.add_argument("paths", nargs="*", help="files or folders (default: configured folders)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    args = parser.parse_args(argv)

    # The printed report already lists every problem, so keep logs quiet unless asked.
    setup_logging(logging.DEBUG if args.verbose else logging.ERROR)
    result = ingest_documents(paths=args.paths or None)
    print(result.format_report())
    return 1 if result.by_status(FileStatus.FAILED) else 0


if __name__ == "__main__":
    sys.exit(main())
