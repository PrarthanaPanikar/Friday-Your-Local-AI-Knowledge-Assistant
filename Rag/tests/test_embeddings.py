"""Stage D tests: local text embeddings.

Fast tests use a mocked SentenceTransformer so no model download is needed.
Tests marked ``slow`` load the real model from disk / HuggingFace â€” run them
with ``pytest -m slow`` or ``pytest`` (no -m flag) to include them.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from rag.embeddings import clear_cache, embed_texts, get_model


# ------------------------------------------------------------------ helpers --

def _make_mock_model(dim: int = 384) -> MagicMock:
    """Return a mock SentenceTransformer that produces deterministic vectors."""
    model = MagicMock()
    model.get_sentence_embedding_dimension.return_value = dim

    def fake_encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        # Return a reproducible unit vector per text (hash-based, not random).
        vecs = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(text)) % (2**31))
            v = rng.standard_normal(dim).astype(np.float32)
            if normalize_embeddings:
                v /= np.linalg.norm(v) + 1e-9
            vecs.append(v)
        return np.array(vecs)

    model.encode.side_effect = fake_encode
    return model


# ===================================================== get_model (mocked) ==


class TestGetModelMocked:
    def setup_method(self):
        clear_cache()

    def teardown_method(self):
        clear_cache()

    def test_returns_same_object_on_second_call(self, monkeypatch):
        mock_model = _make_mock_model()
        with patch("rag.embeddings.SentenceTransformer", return_value=mock_model) as MockST:
            m1 = get_model()
            m2 = get_model()
            assert m1 is m2
            # Constructor called exactly once â€” caching works.
            MockST.assert_called_once()

    def test_different_model_names_load_different_models(self, monkeypatch, tmp_path):
        from dataclasses import replace
        from tests.helpers import make_settings

        s1 = make_settings(tmp_path)
        s2 = replace(s1, embedding_model_name="sentence-transformers/all-mpnet-base-v2")

        mock_a = _make_mock_model()
        mock_b = _make_mock_model()
        call_count = [0]

        def side_effect(name):
            call_count[0] += 1
            return mock_a if "MiniLM" in name else mock_b

        with patch("rag.embeddings.SentenceTransformer", side_effect=side_effect):
            m1 = get_model(s1)
            m2 = get_model(s2)
            m1_again = get_model(s1)
            assert m1 is not m2
            assert m1 is m1_again
            assert call_count[0] == 2  # one load per distinct model name


# ==================================================== embed_texts (mocked) ==


class TestEmbedTextsMocked:
    def setup_method(self):
        clear_cache()

    def teardown_method(self):
        clear_cache()

    def _patched_embed(self, texts, dim=384, **kwargs):
        mock_model = _make_mock_model(dim)
        with patch("rag.embeddings.SentenceTransformer", return_value=mock_model):
            return embed_texts(texts, **kwargs)

    def test_empty_input_returns_empty_list(self):
        result = embed_texts([])
        assert result == []

    def test_returns_one_vector_per_text(self):
        texts = ["hello", "world", "foo"]
        result = self._patched_embed(texts)
        assert len(result) == 3

    def test_each_vector_is_a_python_list(self):
        result = self._patched_embed(["test"])
        assert isinstance(result[0], list)
        assert all(isinstance(x, float) for x in result[0])

    def test_vector_dimension_matches_model(self):
        result = self._patched_embed(["test"], dim=384)
        assert len(result[0]) == 384

    def test_same_text_produces_same_vector(self):
        result1 = self._patched_embed(["deterministic input"])
        clear_cache()
        result2 = self._patched_embed(["deterministic input"])
        # Both results come from the same hash-based mock, so should match.
        assert result1 == result2

    def test_different_texts_produce_different_vectors(self):
        result = self._patched_embed(["alpha beta gamma", "completely different"])
        assert result[0] != result[1]

    def test_no_numpy_arrays_in_output(self):
        result = self._patched_embed(["check types"])
        assert not hasattr(result[0], "dtype"), "Output should be plain Python list, not ndarray"

    def test_batch_size_setting_respected(self, tmp_path):
        from dataclasses import replace
        from tests.helpers import make_settings

        s = replace(make_settings(tmp_path), embedding_batch_size=2)
        mock_model = _make_mock_model()
        with patch("rag.embeddings.SentenceTransformer", return_value=mock_model):
            embed_texts(["a", "b", "c", "d"], settings=s)
            # encode() was called â€” check batch_size kwarg was passed through.
            call_kwargs = mock_model.encode.call_args
            assert call_kwargs.kwargs.get("batch_size") == 2 or \
                   (call_kwargs.args and len(call_kwargs.args) >= 2 and call_kwargs.args[1] == 2)

    def test_clear_cache_forces_model_reload(self):
        mock_model = _make_mock_model()
        with patch("rag.embeddings.SentenceTransformer", return_value=mock_model) as MockST:
            get_model()
            clear_cache()
            get_model()
            assert MockST.call_count == 2


# ==================================================== embed_texts (live) ==


@pytest.mark.slow
class TestEmbedTextsLive:
    """These tests load the real all-MiniLM-L6-v2 model.

    Run with:  uv run pytest -m slow tests/test_embeddings.py
    """

    def setup_method(self):
        clear_cache()

    def teardown_method(self):
        clear_cache()

    def test_live_model_loads_and_embeds(self):
        result = embed_texts(["machine learning"])
        assert len(result) == 1
        assert len(result[0]) == 384

    def test_live_vectors_are_unit_length(self):
        result = embed_texts(["normalised vector test"])
        norm = sum(x ** 2 for x in result[0]) ** 0.5
        assert abs(norm - 1.0) < 1e-5

    def test_live_similar_texts_have_smaller_distance_than_unrelated(self):
        texts = [
            "neural network deep learning",
            "artificial intelligence machine learning",
            "baking bread flour yeast",
        ]
        result = embed_texts(texts)
        v_ml1, v_ml2, v_bread = result

        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            return dot  # vectors are unit-length, so dot = cosine_sim

        sim_ml = cosine(v_ml1, v_ml2)
        sim_unrelated = cosine(v_ml1, v_bread)
        assert sim_ml > sim_unrelated, (
            f"Expected ML texts to be more similar (sim={sim_ml:.3f}) "
            f"than ML vs bread (sim={sim_unrelated:.3f})"
        )

    def test_live_model_is_cached(self):
        # get_model() twice should return same object.
        m1 = get_model()
        m2 = get_model()
        assert m1 is m2
