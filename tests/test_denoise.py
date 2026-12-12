import numpy as np
import pytest

from noise2stars import Denoiser, example_image
from noise2stars.baselines import BASELINES, denoise_baseline


@pytest.fixture(scope="module")
def denoiser():
    return Denoiser(tile=128, overlap=16)


def test_reduces_error_against_truth(field, denoiser):
    clean, _, det, noisy = field
    truth = clean + det.sky
    out = denoiser(noisy)
    assert out.shape == noisy.shape
    assert np.sqrt(np.mean((out - truth) ** 2)) < 0.6 * np.sqrt(np.mean((noisy - truth) ** 2))
    # the background level is preserved
    assert np.median(out) == pytest.approx(np.median(truth), abs=0.15 * det.sky_sigma)


def test_tiling_matches_single_pass(field):
    *_, noisy = field
    whole = Denoiser(tile=256, overlap=32)(noisy)
    tiled = Denoiser(tile=96, overlap=24)(noisy)
    inner = (slice(40, -40), slice(40, -40))
    assert np.max(np.abs(whole[inner] - tiled[inner])) < 0.05 * np.std(noisy)


def test_odd_shapes_and_nans(denoiser, rng):
    img = rng.normal(100, 10, (67, 101))
    img[5, 7] = np.nan
    out = denoiser(img)
    assert out.shape == img.shape and np.isnan(out[5, 7]) and np.isfinite(out).sum() == img.size - 1


def test_rejects_colour_images(denoiser):
    with pytest.raises(ValueError):
        denoiser(np.zeros((8, 8, 3)))


@pytest.mark.parametrize("method", sorted(BASELINES))
def test_baselines_run(field, method):
    *_, noisy = field
    out = denoise_baseline(noisy, method)
    assert out.shape == noisy.shape and np.std(out) < np.std(noisy) * 1.01


def test_bundled_example():
    frame, stack = example_image()
    assert frame.shape == stack.shape == (512, 512)
    assert np.std(stack - frame) > 0
