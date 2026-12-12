"""Clean-up steps that make real detector frames fit the Noise2Void assumptions.

Noise2Void assumes the noise of neighbouring pixels is independent. Many CCD/CMOS frames
also carry *banding*: a small offset shared by a whole row (or column), from readout
electronics. To the network such stripes look like signal, so they survive denoising and
become the most visible artefact. :func:`remove_banding` measures each row/column offset on
the background only (stars masked) and subtracts it.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def source_mask(image: np.ndarray, nsigma: float = 3.0, grow: int = 3) -> np.ndarray:
    """Boolean mask of pixels belonging to (or near) sources, by iterative sigma clipping."""
    x = np.asarray(image, dtype=float)
    finite = np.isfinite(x)
    keep = finite.copy()
    for _ in range(5):
        med = np.median(x[keep])
        std = 1.4826 * np.median(np.abs(x[keep] - med))
        keep = finite & (x < med + nsigma * std)
    mask = finite & ~keep
    if grow:
        mask = ndimage.binary_dilation(mask, iterations=grow)
    return mask | ~finite


def remove_banding(image: np.ndarray, axes: tuple[int, ...] = (1, 0)) -> np.ndarray:
    """Subtract per-row (axis 1) and per-column (axis 0) background offsets.

    The overall background level is preserved; only the stripe pattern is removed.
    """
    x = np.asarray(image, dtype=float).copy()
    masked = np.ma.masked_array(x, mask=source_mask(x))
    level = float(np.ma.median(masked))
    for axis in axes:
        profile = np.ma.median(masked, axis=axis).filled(level) - level
        x -= np.expand_dims(profile, axis)
        masked = np.ma.masked_array(x, mask=masked.mask)
    return x


def repair_cold_pixels(image: np.ndarray, sigma: np.ndarray | float, nsigma: float = 5.0) -> tuple[np.ndarray, int]:
    """Replace pixels far *below* their neighbourhood by the local median.

    Sky signal cannot produce an isolated deep hole, so such pixels are detector defects
    (dead, cold or telegraph-noise pixels). Left in place they break the Noise2Void
    assumption and show up as black specks. Hot pixels are not touched because a bright,
    sharp star can look similar.

    Args:
        image: 2-D image.
        sigma: Noise standard deviation (scalar or per-pixel map).
        nsigma: How many sigma below the 3 x 3 median counts as a defect.

    Returns:
        ``(repaired_image, number_of_pixels_replaced)``.
    """
    x = np.asarray(image, dtype=float)
    med = ndimage.median_filter(x, size=3, mode="reflect")
    bad = (med - x) > nsigma * np.asarray(sigma)
    out = x.copy()
    out[bad] = med[bad]
    return out, int(bad.sum())
