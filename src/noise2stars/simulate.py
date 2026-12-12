"""Synthetic sky images with an exact answer key.

Real telescope images never come with a noise-free version, so the benchmark also uses
simulated star fields: stars with a Moffat point-spread function, a power-law brightness
distribution and a few extended "galaxies", observed through a Poisson-Gaussian detector
(photon noise + read noise). Because the clean image and the star catalogue are known
exactly, detection completeness and photometric accuracy can be measured without guesswork.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def moffat(shape: tuple[int, int], x0: float, y0: float, fwhm: float, beta: float = 3.0) -> np.ndarray:
    """Unit-flux Moffat profile, a good model of a ground-based star image."""
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    yy, xx = np.indices(shape, dtype=float)
    r2 = ((xx - x0) ** 2 + (yy - y0) ** 2) / alpha**2
    psf = (beta - 1.0) / (np.pi * alpha**2) * (1.0 + r2) ** (-beta)
    return psf / psf.sum()


@dataclass(frozen=True)
class Detector:
    """Poisson-Gaussian detector: ``counts = Poisson(gain * (signal + sky)) / gain + N(0, read_noise^2)``.

    Units are ADU. ``gain`` is electrons per ADU.
    """

    sky: float = 100.0
    gain: float = 1.0
    read_noise: float = 5.0

    def observe(self, clean: np.ndarray, rng: np.random.Generator | int | None = None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        electrons = rng.poisson(np.clip(clean + self.sky, 0, None) * self.gain)
        return electrons / self.gain + rng.normal(0.0, self.read_noise, clean.shape)

    @property
    def sky_sigma(self) -> float:
        """Noise standard deviation of an empty sky pixel, in ADU."""
        return float(np.sqrt(self.sky / self.gain + self.read_noise**2))


def star_field(
    shape: tuple[int, int] = (512, 512),
    n_stars: int = 400,
    fwhm: float = 3.0,
    flux_range: tuple[float, float] = (30.0, 30000.0),
    slope: float = 1.5,
    n_galaxies: int = 6,
    rng: np.random.Generator | int | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Simulate a noise-free star field.

    Star brightnesses follow ``N(>F) ~ F^-(slope-1)`` between ``flux_range`` (total ADU per
    star), so faint stars dominate, as on a real sky.

    Returns:
        ``(clean_image, catalogue)``; the catalogue has columns ``x, y, flux`` and
        ``catalogue.attrs["galaxies"]`` holds ``(x, y, size)`` of the extended sources.
    """
    rng = np.random.default_rng(rng)
    h, w = shape
    lo, hi = flux_range
    u = rng.random(n_stars)
    a = 1.0 - slope
    flux = (lo**a + u * (hi**a - lo**a)) ** (1.0 / a)
    x = rng.uniform(4, w - 5, n_stars)
    y = rng.uniform(4, h - 5, n_stars)

    image = np.zeros(shape)
    half = int(np.ceil(6 * fwhm))
    stamp = 2 * half + 1
    for xi, yi, fi in zip(x, y, flux, strict=False):
        cx, cy = int(round(xi)), int(round(yi))
        psf = moffat((stamp, stamp), half + xi - cx, half + yi - cy, fwhm) * fi
        r0, c0 = cy - half, cx - half
        rs, cs = max(r0, 0), max(c0, 0)
        re, ce = min(r0 + stamp, h), min(c0 + stamp, w)
        image[rs:re, cs:ce] += psf[rs - r0:re - r0, cs - c0:ce - c0]

    yy, xx = np.indices(shape, dtype=float)
    galaxies = []
    for _ in range(n_galaxies):
        gx, gy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        size = rng.uniform(4, 14)
        q, theta = rng.uniform(0.3, 1.0), rng.uniform(0, np.pi)
        dx, dy = xx - gx, yy - gy
        u_ = dx * np.cos(theta) + dy * np.sin(theta)
        v_ = (-dx * np.sin(theta) + dy * np.cos(theta)) / q
        profile = np.exp(-((np.hypot(u_, v_) / size) ** 0.5) * 3.0)  # Sersic-like, n = 2
        image += profile / profile.sum() * rng.uniform(3e3, 3e4)
        galaxies.append((gx, gy, size))

    catalogue = pd.DataFrame({"x": x, "y": y, "flux": flux})
    catalogue.attrs["galaxies"] = np.array(galaxies).reshape(-1, 3)  # x, y, size
    return image, catalogue
