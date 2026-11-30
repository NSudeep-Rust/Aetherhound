"""Exercise patch timing and spectra using deterministic audio blocks."""
import numpy as np
import pytest

from config_loader import AudioCfg, BandCfg, DetectCfg, DspCfg
from dsp.streaming import StreamingPatchBuilder


def make_builder(warmup_s=0.0):
    # Five 256-sample FFT windows spaced 64 samples apart need 512 samples.
    return StreamingPatchBuilder(
        AudioCfg(rate=8000, blocksize=128),
        BandCfg(lo_hz=20, hi_hz=3500, notch_harmonics=0),
        DspCfg(nfft=256, hop=64, patch=5),
        DetectCfg(stream_warmup_s=warmup_s),
    )


@pytest.mark.parametrize(
    ("block_count", "expected_patches"),
    [(0, 0), (3, 0), (4, 1), (5, 1), (6, 2), (10, 4)],
)
def test_patch_count_and_shape(block_count, expected_patches):
    builder = make_builder()
    patches = []
    for _ in range(block_count):
        patch = builder.push(np.zeros(128, dtype=np.float32))
        if patch is not None:
            patches.append(patch)

    # The first patch needs four blocks; the retained FFT window means each
    # subsequent patch needs two new blocks.
    assert len(patches) == expected_patches
    for patch in patches:
        assert patch.shape == (5, 129)
        np.testing.assert_array_equal(patch, 0)


def test_warmup_discards_blocks_and_empty_input_does_not_advance_capture():
    builder = make_builder(warmup_s=0.032)  # Two blocks at 8 kHz.
    block = np.zeros(128, dtype=np.float32)

    for _ in range(5):
        assert builder.push(np.array([], dtype=np.float32)) is None
        assert builder.push(block) is None
    patch = builder.push(block)

    assert patch is not None
    assert patch.shape == (5, 129)


def test_streaming_preserves_tone_frequency_across_patches():
    builder = make_builder()
    samples = np.sin(2 * np.pi * 1000 * np.arange(1280) / 8000).astype(np.float32)
    patches = []
    for start in range(0, len(samples), 128):
        patch = builder.push(samples[start : start + 128])
        if patch is not None:
            patches.append(patch)

    assert len(patches) == 4
    for patch in patches:
        assert np.isfinite(patch).all()
        assert np.all(patch >= 0)
        # A 256-point FFT at 8 kHz places 1 kHz in bin 32.
        assert np.argmax(patch.mean(axis=0)) == 32
        assert patch[:, 32].min() > 0.4
