"""Noise model of astronomical detectors and the variance-stabilising transform.

CCD / CMOS pixel values follow, to a very good approximation, a **Poisson-Gaussian**
model: photon shot noise (variance proportional to the signal) plus read noise
(constant variance)::

    Var[x] = a * x + b

The *generalised Anscombe transform* (GAT, Starck & Murtagh) maps such data to values
whose noise is approximately unit-variance Gaussian everywhere, so a denoiser does not
have to cope with noise that changes between the sky background and a bright star.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve, uniform_filter

# 3x3 Laplacian scaled so that, for white noise of variance s^2, the output variance is s^2
_HIGHPASS = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=float) / np.sqrt(20.0)


@dataclass(frozen=True)
class NoiseModel:
    """``Var[x] = a * x + b`` (``a`` is about 1/gain; ``a = 0`` means pure Gaussian noise)."""

    a: float
    b: float

    def sigma(self, x: np.ndarray | float) -> np.ndarray:
        return np.sqrt(np.maximum(self.a * np.asarray(x, dtype=float) + self.b, 1e-12))

    @classmethod
    def from_detector(cls, gain: float, read_noise: float, bias: float = 0.0) -> NoiseModel:
        """Model from detector parameters in ADU: ``Var = (x - bias) / gain + read_noise^2``.

        ``gain`` is in electrons/ADU and ``read_noise`` in ADU (FITS keywords such as
        ``GAIN`` / ``RDNOISE``; check the units your observatory uses).
        """
        if gain <= 0:
            raise ValueError("gain must be positive")
        return cls(1.0 / gain, read_noise**2 - bias / gain)

    @property
    def is_gaussian(self) -> bool:
        return self.a <= 0


def _robust_std(v: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def estimate_noise_model(image: np.ndarray, n_bins: int = 20, window: int = 7) -> NoiseModel:
    """Estimate ``Var[x] = a x + b`` from a single image.

    Pixels are grouped by local mean brightness, only in *smooth* regions (low gradient
    of the local mean) so that real structure such as stars is not mistaken for noise.
    In each group the noise is measured with a high-pass filter and a robust (MAD)
    standard deviation; a line is then fitted through (brightness, variance).

    Most of a typical sky image is background, so the brightness range of smooth pixels is
    often too narrow to pin down the slope. The signal-dependent model is therefore only
    accepted when the smooth pixels span a wide range of brightness, the slope is clearly
    positive, and the model stays sensible (no near-zero variance) down to the darkest
    pixels; otherwise the noise is treated as constant (Gaussian) at the sky level, which
    is what matters most for faint sources. If you know the detector gain and read noise,
    use :meth:`NoiseModel.from_detector` instead.
    """
    x = np.asarray(image, dtype=float)
    finite = np.isfinite(x)
    x = np.where(finite, x, np.nanmedian(x))
    hp = convolve(x, _HIGHPASS, mode="reflect")
    local_mean = uniform_filter(x, window)
    grad = np.hypot(*np.gradient(local_mean))
    smooth = finite & (grad < np.percentile(grad[finite], 60))
    sky = float(np.median(x[finite]))
    sky_var = _robust_std(hp[smooth & (np.abs(local_mean - sky) < 3 * np.sqrt(max(np.var(x[finite]), 1e-12)))]) ** 2
    sky_var = sky_var or _robust_std(hp[smooth]) ** 2
    gaussian = NoiseModel(0.0, max(sky_var, 1e-12))

    vals = local_mean[smooth]
    edges = np.unique(np.percentile(vals, np.linspace(2, 99.9, n_bins + 1)))
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = smooth & (local_mean >= lo) & (local_mean < hi)
        if m.sum() >= 200:
            xs.append(float(np.median(local_mean[m])))
            ys.append(_robust_std(hp[m]) ** 2)
            ns.append(m.sum())
    if len(xs) < 4 or xs[-1] - xs[0] < 10 * np.sqrt(sky_var):
        return gaussian
    xs_, ys_ = np.array(xs), np.array(ys)
    w = np.sqrt(np.array(ns)) / ys_  # variance of a variance estimate grows with the variance
    (a, b), cov = np.polyfit(xs_, ys_, 1, w=w, cov="unscaled")
    resid = ys_ - (a * xs_ + b)
    scale = np.sqrt(np.sum((w * resid) ** 2) / max(len(xs) - 2, 1))
    a_err = np.sqrt(cov[0, 0]) * max(scale, 1.0)
    darkest = float(np.percentile(local_mean[finite], 0.5))
    if a <= 3 * a_err or a * darkest + b < 0.25 * ys_[0] or a * (xs[-1] - xs[0]) < 0.5 * ys_[0]:
        return gaussian
    return NoiseModel(float(a), float(b))


def anscombe(x: np.ndarray, model: NoiseModel) -> np.ndarray:
    """Generalised Anscombe transform: output noise is ~N(0, 1)."""
    x = np.asarray(x, dtype=np.float64)
    if model.is_gaussian:
        return x / np.sqrt(model.b)
    a, b = model.a, model.b
    return (2.0 / a) * np.sqrt(np.maximum(a * x + 0.375 * a * a + b, 0.0))


def inverse_anscombe(y: np.ndarray, model: NoiseModel) -> np.ndarray:
    """Algebraic inverse of :func:`anscombe` (accurate for the moderate-to-high counts of
    astronomical images; exact unbiased inverses matter only at a few photons)."""
    y = np.asarray(y, dtype=np.float64)
    if model.is_gaussian:
        return y * np.sqrt(model.b)
    a, b = model.a, model.b
    return ((a * y / 2.0) ** 2 - 0.375 * a * a - b) / a


#: Knee of the dynamic-range compression, in units of the (stabilised) noise sigma.
STRETCH_KNEE = 20.0


def stretch(y: np.ndarray, knee: float = STRETCH_KNEE) -> np.ndarray:
    """Compress bright values: linear below ``knee`` sigma, logarithmic above.

    Applied after the Anscombe transform. Faint signal (where denoising matters) is left
    untouched, while the brightest star cores, whose noise is not fully stabilised when
    the detector gain is unknown, no longer dominate training. The bias this nonlinearity
    introduces is of order ``(sigma / value)^2`` and negligible for bright pixels.
    """
    return knee * np.arcsinh(np.asarray(y) / knee)


def unstretch(z: np.ndarray, knee: float = STRETCH_KNEE) -> np.ndarray:
    """Inverse of :func:`stretch`."""
    return knee * np.sinh(np.asarray(z) / knee)


def stretched_noise_var(z, knee: float = STRETCH_KNEE):
    """Noise variance after :func:`stretch` of unit-variance data, at stretched value ``z``
    (works for NumPy arrays and PyTorch tensors)."""
    c = np.cosh(z / knee) if isinstance(z, np.ndarray | float) else (z / knee).cosh()
    return 1.0 / c**2
