"""Classical denoisers used as baselines. All run in the variance-stabilised domain, the
same domain as the network, so the comparison is fair."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from .noise import NoiseModel, anscombe, estimate_noise_model, inverse_anscombe


def _gaussian(y: np.ndarray) -> np.ndarray:
    return ndimage.gaussian_filter(y, 1.0)


def _median(y: np.ndarray) -> np.ndarray:
    return ndimage.median_filter(y, 3)


def _wavelet(y: np.ndarray) -> np.ndarray:
    from skimage.restoration import denoise_wavelet

    return denoise_wavelet(y, sigma=1.0, wavelet="db2", mode="soft", method="BayesShrink", rescale_sigma=False)


def _nl_means(y: np.ndarray) -> np.ndarray:
    from skimage.restoration import denoise_nl_means

    return denoise_nl_means(y, h=0.8, sigma=1.0, patch_size=5, patch_distance=6, fast_mode=True)


BASELINES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "gaussian": _gaussian,
    "median": _median,
    "wavelet": _wavelet,
    "nl-means": _nl_means,
}


def denoise_baseline(image: np.ndarray, method: str, model: NoiseModel | None = None) -> np.ndarray:
    """Apply a classical denoiser (``gaussian``, ``median``, ``wavelet`` or ``nl-means``)."""
    if method not in BASELINES:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(BASELINES)}")
    x = np.asarray(image, dtype=np.float64)
    model = model or estimate_noise_model(x)
    y = anscombe(x, model)
    off = np.median(y)
    return inverse_anscombe(BASELINES[method](y - off) + off, model)
