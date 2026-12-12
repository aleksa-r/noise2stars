"""Source detection and instance segmentation of astronomical images (via photutils).

Every connected group of pixels significantly above the sky background becomes a
*segment*; overlapping stars and galaxies are split apart by multi-threshold deblending
(the approach of SExtractor). Each segment is one source (instance) with a centroid,
flux, size and shape.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Segmentation:
    labels: np.ndarray  # 0 = sky, 1..N = source id
    catalog: pd.DataFrame  # one row per source
    background: np.ndarray
    background_rms: np.ndarray

    @property
    def n_sources(self) -> int:
        return len(self.catalog)


def segment_sources(
    image: np.ndarray,
    threshold: float = 3.0,
    npixels: int = 5,
    fwhm: float = 3.0,
    box: int = 64,
    deblend: bool = True,
    measure: np.ndarray | None = None,
    noise_from: np.ndarray | None = None,
) -> Segmentation:
    """Detect and segment sources.

    Args:
        image: 2-D image (raw or denoised; units don't matter).
        threshold: Detection threshold in units of the local background noise (sigma).
        npixels: Minimum number of connected pixels for a source.
        fwhm: FWHM (pixels) of the Gaussian smoothing kernel used for detection.
        box: Mesh size for the background map.
        deblend: Split blended sources (crowded fields such as star clusters).
        measure: Optional image to measure fluxes and shapes on, e.g. the *original* frame
            when ``image`` is the denoised one: detect on the clean image, measure on the
            raw data, so that fluxes keep the original's calibration.
        noise_from: Optional image whose background noise defines "sigma", normally the
            original frame when ``image`` is denoised. A denoised image has much lower noise
            *and* smooth leftover blotches, so measuring sigma on it would make the threshold
            far too permissive; sigma of the original keeps the threshold's meaning.
    """
    from astropy.convolution import convolve
    from photutils.background import Background2D, MedianBackground
    from photutils.segmentation import (
        SourceCatalog,
        deblend_sources,
        detect_sources,
        make_2dgaussian_kernel,
    )

    img = np.nan_to_num(np.asarray(image, dtype=float), nan=float(np.nanmedian(image)))
    bkg = Background2D(img, (box, box), filter_size=(3, 3), bkg_estimator=MedianBackground())
    data = img - bkg.background
    kernel = make_2dgaussian_kernel(fwhm, size=int(2 * round(1.5 * fwhm) + 1))
    conv = convolve(data, kernel)
    # threshold on the *smoothed* image: its noise is lower than the raw rms
    rms = bkg.background_rms
    if noise_from is not None:
        ref = np.nan_to_num(np.asarray(noise_from, dtype=float), nan=float(np.nanmedian(noise_from)))
        rms = Background2D(ref, (box, box), filter_size=(3, 3), bkg_estimator=MedianBackground()).background_rms
    conv_rms = rms * np.sqrt((kernel.array**2).sum())
    new_api = "n_pixels" in inspect.signature(detect_sources).parameters  # photutils >= 3 renamed arguments
    size_kw = {"n_pixels": npixels} if new_api else {"npixels": npixels}
    segm = detect_sources(conv, threshold * conv_rms, **size_kw)
    if segm is None:
        empty = pd.DataFrame(columns=["label", "x", "y", "flux", "area", "fwhm", "ellipticity"])
        return Segmentation(np.zeros(img.shape, int), empty, bkg.background, rms)
    if deblend:
        levels_kw = {"n_levels": 32} if new_api else {"nlevels": 32, "progress_bar": False}
        segm = deblend_sources(conv, segm, contrast=0.005, **size_kw, **levels_kw)
    if measure is not None:
        raw = np.nan_to_num(np.asarray(measure, dtype=float), nan=float(np.nanmedian(measure)))
        if raw.shape != img.shape:
            raise ValueError("measure must have the same shape as image")
        data = raw - Background2D(raw, (box, box), filter_size=(3, 3), bkg_estimator=MedianBackground()).background
    cat = SourceCatalog(data, segm, convolved_data=conv)
    table = pd.DataFrame({
        "label": cat.labels,
        "x": cat.x_centroid if hasattr(cat, "x_centroid") else cat.xcentroid,  # photutils >= 3 / < 3
        "y": cat.y_centroid if hasattr(cat, "y_centroid") else cat.ycentroid,
        "flux": cat.segment_flux,
        "area": np.asarray(cat.area.value, float),
        "fwhm": np.asarray(cat.fwhm.value, float),
        "ellipticity": np.asarray(cat.ellipticity.value, float),
    })
    return Segmentation(segm.data, table, bkg.background, rms)


def match(xy_a: np.ndarray, xy_b: np.ndarray, radius: float = 2.5) -> np.ndarray:
    """For each point in ``a``, the index of the nearest point in ``b`` within ``radius``
    (or -1). One-to-one: a ``b`` point is used at most once (closest pair first)."""
    from scipy.spatial import cKDTree

    out = np.full(len(xy_a), -1)
    if len(xy_a) == 0 or len(xy_b) == 0:
        return out
    dist, idx = cKDTree(xy_b).query(xy_a, distance_upper_bound=radius)
    order = np.argsort(dist)
    used = set()
    for i in order:
        if np.isfinite(dist[i]) and idx[i] not in used:
            out[i] = idx[i]
            used.add(idx[i])
    return out
