"""Tests for rag.ocr â€” Phase 6A.

All tests that require a real Tesseract binary are marked ``@pytest.mark.slow``
and skipped in the standard test run.  Every other test uses mocks so it
runs without pytesseract or Pillow installed.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from rag.ocr import OcrResult, _compute_ocr_metrics, _parse_conf, is_tesseract_available, ocr_page


# ========================================================== _parse_conf ====
class TestParseConf:
    """Unit tests for the confidence value parser."""

    def test_integer_accepted(self):
        assert _parse_conf(85) == pytest.approx(85.0)

    def test_float_accepted(self):
        assert _parse_conf(72.3) == pytest.approx(72.3)

    def test_numeric_string_integer(self):
        assert _parse_conf("90") == pytest.approx(90.0)

    def test_numeric_string_float(self):
        assert _parse_conf("63.5") == pytest.approx(63.5)

    def test_zero_is_valid(self):
        assert _parse_conf(0) == pytest.approx(0.0)

    def test_hundred_is_valid(self):
        assert _parse_conf(100) == pytest.approx(100.0)

    def test_negative_one_returns_none(self):
        """Tesseract's structural-row sentinel must be rejected."""
        assert _parse_conf(-1) is None

    def test_negative_float_returns_none(self):
        assert _parse_conf(-0.5) is None

    def test_non_numeric_string_returns_none(self):
        assert _parse_conf("not_a_number") is None

    def test_empty_string_returns_none(self):
        assert _parse_conf("") is None

    def test_none_returns_none(self):
        assert _parse_conf(None) is None

    def test_list_returns_none(self):
        assert _parse_conf([80]) is None

    def test_inf_returns_none(self):
        import math
        assert _parse_conf(math.inf) is None

    def test_nan_returns_none(self):
        import math
        assert _parse_conf(math.nan) is None


# ================================================== _compute_ocr_metrics ====
class TestComputeOcrMetrics:
    """Unit tests for word-population counting and metric calculation."""

    def _make_data(self, entries: list[tuple]) -> dict:
        """Build an image_to_data-style dict from (conf, text) tuples."""
        return {
            "conf": [e[0] for e in entries],
            "text": [e[1] for e in entries],
        }

    # ---- word-population counting ----------------------------------------

    def test_empty_text_rows_excluded_from_total_words(self):
        # Rows with empty text are structural rows; must not count.
        data = self._make_data([
            (-1, ""),    # structural row: conf=-1, empty text
            (85, ""),    # conf valid but text empty â†’ not a word
            (80, "Hello"),
        ])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 1

    def test_negative_conf_rows_excluded_from_total_words(self):
        # conf=-1 with non-empty text â†’ not a valid word (layout artifact).
        data = self._make_data([
            (-1, "LAYOUT"),
            (90, "real"),
        ])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 1
        assert result.text == "real"

    def test_non_numeric_conf_excluded_from_total_words(self):
        data = self._make_data([
            ("bad_conf", "word"),
            (75, "good"),
        ])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 1
        assert result.text == "good"

    def test_whitespace_only_text_excluded_from_total_words(self):
        data = self._make_data([
            (80, "   "),    # strip â†’ empty â†’ not a word
            (70, "text"),
        ])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 1
        assert result.text == "text"

    def test_all_structural_rows_gives_zero_total(self):
        data = self._make_data([(-1, ""), (-1, ""), (-1, "")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 0
        assert result.accepted_words == 0
        assert result.mean_conf == pytest.approx(0.0)
        assert result.accept_ratio == pytest.approx(0.0)
        assert result.text == ""

    def test_empty_data_dict(self):
        result = _compute_ocr_metrics({"conf": [], "text": []}, min_word_confidence=60)
        assert result.total_words == 0
        assert result.text == ""

    # ---- acceptance and metrics ------------------------------------------

    def test_all_words_above_threshold_accepted(self):
        data = self._make_data([(85, "Hello"), (90, "world"), (75, "test")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 3
        assert result.accepted_words == 3
        assert result.accept_ratio == pytest.approx(1.0)
        assert result.mean_conf == pytest.approx((85 + 90 + 75) / 3)

    def test_no_words_above_threshold(self):
        data = self._make_data([(30, "xqz"), (20, "zzz"), (40, "abc")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 3
        assert result.accepted_words == 0
        assert result.accept_ratio == pytest.approx(0.0)
        assert result.mean_conf == pytest.approx(0.0)
        assert result.text == ""

    def test_mixed_confs_counts_and_text_correct(self):
        # 4 valid words total; 2 above threshold.
        data = self._make_data([
            (80, "Hello"),
            (20, "xqz"),
            (-1, ""),        # structural
            (75, "world"),
            (10, "zzz"),
        ])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 4
        assert result.accepted_words == 2
        assert result.accept_ratio == pytest.approx(0.5)
        assert result.mean_conf == pytest.approx((80 + 75) / 2)
        assert result.text == "Hello world"

    def test_mostly_gibberish_low_ratio(self):
        """5 of 40 words pass: ratio = 0.125, well below default 0.5."""
        entries = [(10, f"x{i}") for i in range(35)]  # 35 low-conf
        entries += [(85, f"word{i}") for i in range(5)]  # 5 high-conf
        data = self._make_data(entries)
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 40
        assert result.accepted_words == 5
        assert result.accept_ratio == pytest.approx(5 / 40)
        assert result.mean_conf == pytest.approx(85.0)

    def test_numeric_string_confs_accepted(self):
        """Confidence values arriving as strings must be treated as numbers."""
        data = self._make_data([("80", "Hello"), ("70", "world")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 2
        assert result.accepted_words == 2
        assert result.mean_conf == pytest.approx(75.0)

    def test_zero_conf_valid_word_does_not_pass_default_threshold(self):
        """conf=0 is a valid word (not structural) but won't pass threshold=60."""
        data = self._make_data([(0, "word")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.total_words == 1
        assert result.accepted_words == 0
        assert result.text == ""

    def test_text_excludes_low_confidence_words(self):
        data = self._make_data([(85, "Hello"), (15, "xqz"), (75, "world")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert "xqz" not in result.text
        assert result.text == "Hello world"

    def test_text_joins_with_single_space(self):
        data = self._make_data([(90, "one"), (90, "two"), (90, "three")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.text == "one two three"

    def test_threshold_at_exact_boundary_included(self):
        """Word at exactly min_word_confidence must be accepted (>=, not >)."""
        data = self._make_data([(60, "exact")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.accepted_words == 1
        assert result.text == "exact"

    def test_threshold_one_below_boundary_excluded(self):
        data = self._make_data([(59, "below")])
        result = _compute_ocr_metrics(data, min_word_confidence=60)
        assert result.accepted_words == 0
        assert result.text == ""


# ===================================================== is_tesseract_available ====
class TestIsTesseractAvailable:
    def test_returns_true_when_pytesseract_works(self):
        mock_pt = MagicMock()
        mock_pt.get_tesseract_version.return_value = "5.0.0"
        with patch.dict(sys.modules, {"pytesseract": mock_pt}):
            assert is_tesseract_available() is True

    def test_returns_false_when_import_error(self):
        with patch.dict(sys.modules, {"pytesseract": None}):
            assert is_tesseract_available() is False

    def test_returns_false_when_binary_missing(self):
        mock_pt = MagicMock()
        mock_pt.get_tesseract_version.side_effect = OSError("not found")
        with patch.dict(sys.modules, {"pytesseract": mock_pt}):
            assert is_tesseract_available() is False

    def test_returns_false_on_any_exception(self):
        mock_pt = MagicMock()
        mock_pt.get_tesseract_version.side_effect = RuntimeError("unexpected")
        with patch.dict(sys.modules, {"pytesseract": mock_pt}):
            assert is_tesseract_available() is False


# ========================================================== ocr_page ====
class TestOcrPage:
    """Tests for ocr_page().  All use a real PyMuPDF page built in memory."""

    def _make_page(self, text: str | None = None) -> "pymupdf.Page":
        """Create an in-memory single-page PDF and return its page object.

        The PDF is kept open for the duration of the test via a list; the
        caller does not need to manage lifetime (the fixture closes it).
        """
        import pymupdf
        doc = pymupdf.open()
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=14)
        # Store doc reference so it stays open.
        self.__doc = doc  # noqa: SLF001
        return page

    def _make_mock_data(self, entries: list[tuple]) -> dict:
        return {"conf": [e[0] for e in entries], "text": [e[1] for e in entries]}

    # ---- mocked Tesseract tests (fast, no binary needed) -----------------

    def test_returns_ocr_result_on_success(self):
        page = self._make_page("Hello world")
        mock_pt = MagicMock()
        mock_pt.Output.DICT = "dict"
        mock_pt.image_to_data.return_value = self._make_mock_data([
            (85, "Hello"), (90, "world"),
        ])
        mock_pil = MagicMock()
        mock_pil.Image.open.return_value = MagicMock()
        with patch.dict(sys.modules, {"pytesseract": mock_pt, "PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            result = ocr_page(page, dpi=150, language="eng", min_word_confidence=60)
        assert result.text == "Hello world"
        assert result.total_words == 2
        assert result.accepted_words == 2
        assert result.mean_conf == pytest.approx(87.5)
        assert result.accept_ratio == pytest.approx(1.0)

    def test_respects_dpi_in_matrix(self):
        import pymupdf
        page = self._make_page()
        matrices_seen: list = []
        real_get_pixmap = pymupdf.Page.get_pixmap

        def capture_matrix(self, **kwargs):
            matrices_seen.append(kwargs.get("matrix"))
            return real_get_pixmap(self, **kwargs)

        mock_pt = MagicMock()
        mock_pt.Output.DICT = "dict"
        mock_pt.image_to_data.return_value = {"conf": [], "text": []}
        mock_pil = MagicMock()
        mock_pil.Image.open.return_value = MagicMock()
        with patch.object(pymupdf.Page, "get_pixmap", capture_matrix):
            with patch.dict(sys.modules, {"pytesseract": mock_pt, "PIL": mock_pil, "PIL.Image": mock_pil.Image}):
                ocr_page(page, dpi=200, language="eng", min_word_confidence=60)
        assert matrices_seen, "get_pixmap was not called"
        m = matrices_seen[0]
        assert m.a == pytest.approx(200 / 72, rel=1e-3)

    def test_respects_language_parameter(self):
        page = self._make_page()
        mock_pt = MagicMock()
        mock_pt.Output.DICT = "dict"
        mock_pt.image_to_data.return_value = {"conf": [], "text": []}
        mock_pil = MagicMock()
        mock_pil.Image.open.return_value = MagicMock()
        with patch.dict(sys.modules, {"pytesseract": mock_pt, "PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            ocr_page(page, dpi=150, language="fra", min_word_confidence=60)
        call_kwargs = mock_pt.image_to_data.call_args
        assert call_kwargs.kwargs.get("lang") == "fra" or call_kwargs.args[1] == "fra"

    def test_returns_empty_result_on_tesseract_error(self):
        page = self._make_page()
        mock_pt = MagicMock()
        mock_pt.Output.DICT = "dict"
        mock_pt.image_to_data.side_effect = RuntimeError("tesseract failed")
        mock_pil = MagicMock()
        mock_pil.Image.open.return_value = MagicMock()
        with patch.dict(sys.modules, {"pytesseract": mock_pt, "PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            result = ocr_page(page, dpi=150, language="eng", min_word_confidence=60)
        assert result.text == ""
        assert result.mean_conf == pytest.approx(0.0)
        assert result.accept_ratio == pytest.approx(0.0)

    def test_never_raises_on_any_exception(self):
        page = self._make_page()
        mock_pt = MagicMock()
        mock_pt.Output.DICT = "dict"
        mock_pt.image_to_data.side_effect = Exception("catastrophic")
        mock_pil = MagicMock()
        mock_pil.Image.open.side_effect = Exception("image error too")
        with patch.dict(sys.modules, {"pytesseract": mock_pt, "PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            # Must not raise.
            result = ocr_page(page, dpi=150, language="eng", min_word_confidence=60)
        assert isinstance(result, OcrResult)

    def test_returns_empty_when_pytesseract_not_installed(self):
        page = self._make_page()
        with patch.dict(sys.modules, {"pytesseract": None, "PIL": None, "PIL.Image": None}):
            result = ocr_page(page, dpi=150, language="eng", min_word_confidence=60)
        assert result.text == ""
        assert result.total_words == 0

    def test_all_negative_conf_data_returns_empty(self):
        page = self._make_page()
        mock_pt = MagicMock()
        mock_pt.Output.DICT = "dict"
        mock_pt.image_to_data.return_value = self._make_mock_data([
            (-1, ""), (-1, ""), (-1, ""),
        ])
        mock_pil = MagicMock()
        mock_pil.Image.open.return_value = MagicMock()
        with patch.dict(sys.modules, {"pytesseract": mock_pt, "PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            result = ocr_page(page, dpi=150, language="eng", min_word_confidence=60)
        assert result.total_words == 0
        assert result.text == ""
        assert result.accept_ratio == pytest.approx(0.0)

    def test_low_confidence_words_excluded_from_text(self):
        page = self._make_page()
        mock_pt = MagicMock()
        mock_pt.Output.DICT = "dict"
        mock_pt.image_to_data.return_value = self._make_mock_data([
            (85, "good"), (20, "bad"), (75, "also_good"),
        ])
        mock_pil = MagicMock()
        mock_pil.Image.open.return_value = MagicMock()
        with patch.dict(sys.modules, {"pytesseract": mock_pt, "PIL": mock_pil, "PIL.Image": mock_pil.Image}):
            result = ocr_page(page, dpi=150, language="eng", min_word_confidence=60)
        assert "bad" not in result.text
        assert result.text == "good also_good"

    # ---- live tests (require Tesseract binary) ----------------------------

    @pytest.mark.slow
    def test_ocr_page_live_text_recovered(self, tmp_path):
        """Real Tesseract: a page with known text should be recovered."""
        import pymupdf
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(
            pymupdf.Rect(50, 100, 500, 400),
            "The quick brown fox jumps over the lazy dog.",
            fontsize=36,
        )
        # Render to pixmap and back to PDF so the page has a raster image.
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        img_doc = pymupdf.open()
        img_page = img_doc.new_page(width=pix.width, height=pix.height)
        img_page.insert_image(img_page.rect, pixmap=pix)
        result = ocr_page(img_page, dpi=300, language="eng", min_word_confidence=50)
        assert result.total_words > 0
        assert result.mean_conf > 50.0
        # Tesseract should recover most of the words
        for word in ("quick", "brown", "fox"):
            assert word.lower() in result.text.lower(), f"'{word}' not found in OCR output"

    @pytest.mark.slow
    def test_ocr_page_live_blank_returns_empty(self):
        """Real Tesseract: a blank white page should produce empty text."""
        result = ocr_page(self._make_page(), dpi=150, language="eng", min_word_confidence=60)
        assert result.text.strip() == ""
