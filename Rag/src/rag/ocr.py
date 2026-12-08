"""OCR support for the RAG pipeline â€” Stage A helper.

Phase 6A: PDF page OCR via PyMuPDF + Tesseract.
Phase 6B (future): standalone image files.

This module is intentionally isolated from the rest of the pipeline.
``ingestion.py`` imports it lazily (only when ``settings.ocr_enabled`` is
True) so the full pipeline works without pytesseract or Pillow installed.

Public API
----------
``OcrResult``             â€” dataclass carrying text and quality metrics.
``is_tesseract_available()`` â€” runtime check for Tesseract availability.
``ocr_page(page, dpi, language, min_word_confidence)``
                          â€” OCR one PyMuPDF page; never raises.
"""
from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytesseract

if TYPE_CHECKING:  # avoid a hard import at module level
    import pymupdf

logger = logging.getLogger(__name__)

# Configure Tesseract path from environment
tesseract_cmd = os.getenv("TESSERACT_CMD")
if tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


# ------------------------------------------------------------------ #
# Result type
# ------------------------------------------------------------------ #

@dataclass
class OcrResult:
    """Quality-annotated OCR output for one page or image.

    Attributes
    ----------
    text:
        Words that passed ``min_word_confidence``, joined with single
        spaces, stripped of leading/trailing whitespace.
    mean_conf:
        Mean Tesseract confidence of *accepted* words (0.0 â€“ 100.0).
        Exactly 0.0 when no words were accepted or OCR failed entirely.
    accept_ratio:
        ``accepted_words / total_words``.  0.0 when ``total_words == 0``.
    total_words:
        Number of valid word detections: rows where text is non-empty
        after stripping, confidence is a non-negative number.
    accepted_words:
        Words whose confidence >= ``min_word_confidence``.
    """

    text: str
    mean_conf: float
    accept_ratio: float
    total_words: int
    accepted_words: int


# Sentinel returned on any failure (Tesseract unavailable, exception, etc.)
_EMPTY_RESULT = OcrResult(
    text="",
    mean_conf=0.0,
    accept_ratio=0.0,
    total_words=0,
    accepted_words=0,
)


# ------------------------------------------------------------------ #
# Availability check
# ------------------------------------------------------------------ #

def is_tesseract_available() -> bool:
    """Return True only if pytesseract is importable and tesseract is on PATH."""
    try:
        import pytesseract  # noqa: PLC0415
        pytesseract.get_tesseract_version()
        return True
    except ImportError:
        return False
    except Exception:  # OSError, TesseractNotFoundError, etc.
        return False


# ------------------------------------------------------------------ #
# Word-population helpers
# ------------------------------------------------------------------ #

def _parse_conf(raw: object) -> float | None:
    """Parse a Tesseract confidence value to float, or return None if invalid.

    Accepts int, float, or numeric string. Returns None for non-numeric
    values, non-finite floats, or values < 0 (structural / layout rows).
    """
    try:
        value = float(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    import math
    if not math.isfinite(value):
        return None
    if value < 0:
        return None
    return value


def _compute_ocr_metrics(
    data: dict,
    min_word_confidence: int,
) -> OcrResult:
    """Derive OcrResult from an ``image_to_data(output_type=Output.DICT)`` dict.

    A row is a *valid word* when:
      1. Its ``text`` is non-empty after stripping.
      2. Its ``conf`` can be parsed as a non-negative finite number.

    Only valid words contribute to ``total_words`` and ``accept_ratio``.
    Accepted words are those whose parsed conf >= ``min_word_confidence``.
    """
    confs_raw: list = data.get("conf", [])
    texts_raw: list = data.get("text", [])

    total_words = 0
    accepted_texts: list[str] = []
    accepted_confs: list[float] = []

    for raw_conf, raw_text in zip(confs_raw, texts_raw):
        word = str(raw_text).strip() if raw_text is not None else ""
        if not word:
            # Empty text â†’ structural layout row; skip entirely.
            continue
        conf = _parse_conf(raw_conf)
        if conf is None:
            # Non-numeric or negative confidence â†’ not a usable word.
            continue
        # This row is a valid word.
        total_words += 1
        if conf >= min_word_confidence:
            accepted_texts.append(word)
            accepted_confs.append(conf)

    accepted_words = len(accepted_confs)
    mean_conf = sum(accepted_confs) / accepted_words if accepted_confs else 0.0
    accept_ratio = accepted_words / total_words if total_words > 0 else 0.0
    text = " ".join(accepted_texts)

    return OcrResult(
        text=text,
        mean_conf=mean_conf,
        accept_ratio=accept_ratio,
        total_words=total_words,
        accepted_words=accepted_words,
    )


# ------------------------------------------------------------------ #
# Phase 6A: PDF page OCR
# ------------------------------------------------------------------ #

def ocr_page(
    page: "pymupdf.Page",
    dpi: int,
    language: str,
    min_word_confidence: int,
) -> OcrResult:
    """Render one PyMuPDF page as a PIL image and run Tesseract on it.

    Args:
        page:                 A ``pymupdf.Page`` object (open PDF page).
        dpi:                  Render resolution.  300 is a good default.
        language:             Tesseract language code, e.g. ``"eng"`` or
                              ``"eng+hin"``.
        min_word_confidence:  Per-word confidence threshold (0â€“100).
                              Words below this are excluded from both the
                              accepted text and the confidence mean.

    Returns:
        ``OcrResult``.  ``text`` and all metrics are 0/empty on any failure.
        This function **never raises**.
    """
    try:
        import pytesseract  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415
    except ImportError:
        logger.warning(
            "OCR skipped for page %d: pytesseract or Pillow is not installed. "
            "Run: uv sync --extra ocr",
            page.number + 1,
        )
        return _EMPTY_RESULT

    try:
        # Render the page to an in-memory pixmap at the requested DPI.
        # matrix = scale factor relative to 72 DPI (PyMuPDF's internal unit).
        import pymupdf  # noqa: PLC0415
        matrix = pymupdf.Matrix(dpi / 72, dpi / 72)
        pixmap = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB)

        # Convert pixmap to PIL Image without writing a temp file.
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))

        # Run Tesseract with image_to_data to get per-word confidence scores.
        # output_type=Output.DICT avoids a pandas dependency.
        data = pytesseract.image_to_data(
            image,
            lang=language,
            output_type=pytesseract.Output.DICT,
            config="--psm 3",
        )

        return _compute_ocr_metrics(data, min_word_confidence)

    except Exception as exc:
        logger.warning(
            "OCR failed for page %d: %s: %s",
            page.number + 1,
            type(exc).__name__,
            exc,
        )
        return _EMPTY_RESULT
