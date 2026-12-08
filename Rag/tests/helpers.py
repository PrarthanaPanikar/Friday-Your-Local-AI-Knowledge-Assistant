"""Small builders that create tiny sample files for tests (no large PDFs needed)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import docx
import pymupdf

from rag.config import Settings, get_settings

LONG_TEXT = "This slide contains enough readable words to pass the minimum text threshold easily."


def make_settings(root: Path, **overrides) -> Settings:
    """Settings whose project root and folders live inside ``root`` (a tmp folder)."""
    data = root / "data"
    base = replace(
        get_settings(),
        project_root=root,
        pdf_dir=data / "pdf",
        text_dir=data / "text_files",
        processed_dir=data / "processed",
        vector_store_dir=root / "vector_store",
    )
    settings = replace(base, **overrides) if overrides else base
    settings.ensure_directories()
    return settings


def make_pdf(path: Path, pages: list[str | None], image_pages: tuple[int, ...] = ()) -> Path:
    """Create a PDF. ``pages[i]`` is that page's text (None = blank page).

    Pages listed (0-based) in ``image_pages`` also get a picture, which mimics
    a slide or scanned page when the page has no text.
    """
    doc = pymupdf.open()
    for index, text in enumerate(pages):
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=11)
        if index in image_pages:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
            pix.clear_with(180)
            page.insert_image(pymupdf.Rect(300, 600, 400, 700), pixmap=pix)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    doc.close()
    return path


def make_encrypted_pdf(path: Path, password: str = "secret") -> Path:
    doc = pymupdf.open()
    doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 750), LONG_TEXT, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path), encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw="owner-" + password)
    doc.close()
    return path


def make_docx(path: Path, paragraphs: list[str] | None = None, table: list[list[str]] | None = None,
              title: str | None = None, author: str | None = None, table_after: int | None = None) -> Path:
    """Create a DOCX. If ``table_after`` is n, the table is inserted after n paragraphs."""
    document = docx.Document()
    paragraphs = paragraphs or []

    def add_table() -> None:
        t = document.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, value in enumerate(row):
                t.cell(r, c).text = value

    for index, text in enumerate(paragraphs):
        if table and table_after == index:
            add_table()
        document.add_paragraph(text)
    if table and (table_after is None or table_after >= len(paragraphs)):
        add_table()
    if title:
        document.core_properties.title = title
    if author:
        document.core_properties.author = author
    path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(path))
    return path


def write_text(path: Path, text: str | bytes, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text if isinstance(text, bytes) else text.encode(encoding))
    return path


def make_image_pdf(path: Path, num_pages: int = 1) -> Path:
    """Create a PDF where every page contains only an embedded raster image.

    ``page.get_text()`` returns "" on these pages (no selectable text layer),
    but ``page.get_images()`` returns a non-empty list â€” simulating a scanned
    document.  This exercises the OCR trigger condition:
      ``len(text.strip()) < min_chars_per_page  AND  has_images is True``.
    """
    import pymupdf

    doc = pymupdf.open()
    for _ in range(num_pages):
        page = doc.new_page(width=400, height=300)
        # Create a small solid-colour pixmap and embed it as the page content.
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 400, 300), False)
        pix.clear_with(220)  # light grey background
        page.insert_image(page.rect, pixmap=pix)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    doc.close()
    return path
