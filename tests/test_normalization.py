"""Regression coverage for the fixed-reference audio feature transform."""
import numpy as np
import pytest

from dsp.normalization import load_reference_scale, normalise_spectrogram


def test_normalization_known_values_and_input_preservation():
    magnitudes = np.array([[-4.0, 0.0, 2.0], [6.0, 14.0, 30.0]])
    original = magnitudes.copy()

    result = normalise_spectrogram(magnitudes, reference_scale=2.0)

    np.testing.assert_allclose(result, [[0, 0, 1], [2, 3, 4]], atol=1e-6)
    np.testing.assert_array_equal(magnitudes, original)
    assert result.dtype == np.float32


def test_fixed_reference_preserves_level_and_patch_independence():
    patch = np.array([[1.0, 3.0]], dtype=np.float32)
    original = normalise_spectrogram(patch, 1.0)
    louder = normalise_spectrogram(patch * 2, 1.0)
    batch = normalise_spectrogram(np.stack([patch, patch * 100]), 1.0)

    np.testing.assert_allclose(original, [[1.0, 2.0]], atol=1e-6)
    np.testing.assert_allclose(louder, [[np.log2(3), np.log2(7)]], rtol=1e-6)
    np.testing.assert_array_equal(batch[0], original)
    assert np.all(louder > original)


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_normalization_rejects_invalid_reference_scale(scale):
    with pytest.raises(ValueError, match="finite and positive"):
        normalise_spectrogram(np.ones((2, 3)), scale)


def test_load_reference_scale(tmp_path):
    path = tmp_path / "ref_scale.txt"
    path.write_text("  2.5\n")
    assert load_reference_scale(path) == 2.5


@pytest.mark.parametrize("value", ["0", "-2", "nan", "inf", "-inf"])
def test_load_reference_scale_rejects_invalid_values(tmp_path, value):
    path = tmp_path / "ref_scale.txt"
    path.write_text(value)
    with pytest.raises(ValueError, match="finite positive"):
        load_reference_scale(path)
