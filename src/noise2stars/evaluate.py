"""Benchmark denoisers on images where the right answer is known.

The question an astronomer cares about is not "is the picture smoother?" but
"can I find more real stars, and are their brightnesses still right?". So on top of
pixel error the benchmark measures:

* **residual noise** - RMS difference from the noise-free image, in units of the sky noise;
* **completeness** - fraction of true stars recovered when the detection threshold is set
  so that every method makes the *same* number of false detections (a fair, threshold-free
  comparison: a method cannot win by simply lowering its threshold);
* **photometry error** - median relative error of aperture fluxes of faint stars, and their
  median bias (over-smoothing leaks flux out of the aperture and shows up as negative bias);
* **FWHM ratio** - apparent size of bright stars after / before denoising (blurring > 1).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from .simulate import Detector


def find_peaks(image: np.ndarray, fwhm: float = 3.0, sky: float | None = None) -> pd.DataFrame:
    """Local maxima of the PSF-matched-filtered image, scored by height above the sky."""
    img = np.asarray(image, float)
    sky = float(np.median(img)) if sky is None else sky
    smooth = ndimage.gaussian_filter(img - sky, fwhm / 2.355)
    size = max(3, int(round(fwhm)) | 1)
    is_peak = smooth == ndimage.maximum_filter(smooth, size=size, mode="nearest")
    is_peak &= smooth > 0
    border = int(np.ceil(fwhm))
    is_peak[:border] = is_peak[-border:] = False
    is_peak[:, :border] = is_peak[:, -border:] = False
    yy, xx = np.nonzero(is_peak)
    return pd.DataFrame({"x": xx, "y": yy, "score": smooth[yy, xx]}).sort_values("score", ascending=False)


def completeness_at_fixed_false_positives(
    peaks: pd.DataFrame,
    truth: pd.DataFrame,
    n_false: int,
    radius: float = 2.0,
    ignore: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Walk down the peak list (brightest first) until ``n_false`` unmatched peaks are seen.

    Returns:
        ``(completeness, found)`` where ``found`` flags which truth rows were recovered.
    """
    tree = cKDTree(truth[["x", "y"]].to_numpy())
    found = np.zeros(len(truth), bool)
    ignore_tree = cKDTree(ignore[:, :2]) if ignore is not None and len(ignore) else None
    false = 0
    for x, y in peaks[["x", "y"]].to_numpy():
        idx = tree.query_ball_point((x, y), radius)
        idx = [i for i in idx if not found[i]]
        if idx:
            d = [np.hypot(truth.x.iat[i] - x, truth.y.iat[i] - y) for i in idx]
            found[idx[int(np.argmin(d))]] = True
            continue
        if ignore_tree is not None:
            # peaks inside extended galaxies are neither hits nor false alarms
            near = ignore_tree.query_ball_point((x, y), 0)
            dist, j = ignore_tree.query((x, y))
            if near or dist < 2.0 * ignore[j, 2]:
                continue
        false += 1
        if false >= n_false:
            break
    return float(found.mean()), found


def aperture_flux(
    image: np.ndarray, x: np.ndarray, y: np.ndarray, r: float, sky_in: float, sky_out: float
) -> np.ndarray:
    """Circular-aperture photometry with a local median sky from an annulus."""
    from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture, aperture_photometry

    pos = np.column_stack([x, y])
    ap = CircularAperture(pos, r)
    sky = ApertureStats(image, CircularAnnulus(pos, sky_in, sky_out)).median
    raw = aperture_photometry(image, ap)["aperture_sum"].data
    return np.asarray(raw - sky * ap.area)


def second_moment_fwhm(image: np.ndarray, x: np.ndarray, y: np.ndarray, half: int = 6) -> np.ndarray:
    """FWHM of each star from intensity-weighted second moments (Gaussian equivalent)."""
    out = np.full(len(x), np.nan)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    for k, (xi, yi) in enumerate(zip(np.round(x).astype(int), np.round(y).astype(int), strict=False)):
        stamp = image[yi - half:yi + half + 1, xi - half:xi + half + 1]
        if stamp.shape != xx.shape:
            continue
        s = stamp - np.median(np.concatenate([stamp[0], stamp[-1], stamp[:, 0], stamp[:, -1]]))
        s = np.clip(s, 0, None)
        if s.sum() <= 0:
            continue
        cx, cy = (s * xx).sum() / s.sum(), (s * yy).sum() / s.sum()
        var = (s * ((xx - cx) ** 2 + (yy - cy) ** 2)).sum() / s.sum() / 2.0
        out[k] = 2.355 * np.sqrt(max(var, 0))
    return out


def evaluate(
    clean: np.ndarray,
    noisy: np.ndarray,
    catalogue: pd.DataFrame,
    detector: Detector,
    methods: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    fwhm: float = 3.0,
    false_per_megapixel: float = 100.0,
) -> pd.DataFrame:
    """Score every method (plus the raw noisy image) on one simulated observation.

    Args:
        clean: Noise-free image (without sky).
        noisy: ``detector.observe(clean)``.
        catalogue: Output of :func:`noise2stars.simulate.star_field` (``x, y, flux``).
        detector: The detector used to make ``noisy``.
        methods: ``name -> function(noisy) -> denoised`` (same units as ``noisy``).
        fwhm: Star FWHM in pixels.
        false_per_megapixel: False-detection budget for the completeness metric.
    """
    truth_image = clean + detector.sky
    sigma = detector.sky_sigma
    n_false = max(1, int(round(false_per_megapixel * clean.size / 1e6)))
    ignore = catalogue.attrs.get("galaxies")

    r_ap = 1.5 * fwhm
    true_ap = aperture_flux(truth_image, catalogue.x.to_numpy(), catalogue.y.to_numpy(), r_ap, 4 * fwhm, 6 * fwhm)
    snr = true_ap / (sigma * np.sqrt(np.pi * r_ap**2))
    faint = (snr > 3) & (snr < 15)

    tree = cKDTree(catalogue[["x", "y"]].to_numpy())
    nn = tree.query(catalogue[["x", "y"]].to_numpy(), k=2)[0][:, 1]
    bright = (snr > 50) & (nn > 4 * fwhm)
    fwhm_true = second_moment_fwhm(truth_image, catalogue.x.to_numpy()[bright], catalogue.y.to_numpy()[bright])

    rows = []
    for name, fn in {"noisy": lambda z: z, **methods}.items():
        est = np.asarray(fn(noisy), float)
        peaks = find_peaks(est, fwhm, sky=detector.sky)
        comp, found = completeness_at_fixed_false_positives(peaks, catalogue, n_false, ignore=ignore)
        xf, yf = catalogue.x.to_numpy()[faint], catalogue.y.to_numpy()[faint]
        flux = aperture_flux(est, xf, yf, r_ap, 4 * fwhm, 6 * fwhm)
        rel = (flux - true_ap[faint]) / true_ap[faint]
        f = second_moment_fwhm(est, catalogue.x.to_numpy()[bright], catalogue.y.to_numpy()[bright])
        rows.append({
            "method": name,
            "residual_noise": float(np.sqrt(np.mean((est - truth_image) ** 2)) / sigma),
            "completeness": comp,
            "faint_completeness": float(found[faint].mean()) if faint.any() else np.nan,
            "photometry_error": float(np.median(np.abs(rel))) if faint.any() else np.nan,
            "photometry_bias": float(np.median(rel)) if faint.any() else np.nan,
            "fwhm_ratio": float(np.nanmedian(f / fwhm_true)) if bright.any() else np.nan,
        })
    out = pd.DataFrame(rows).set_index("method")
    out.attrs.update(n_stars=len(catalogue), n_faint=int(faint.sum()), n_bright=int(bright.sum()), n_false=n_false)
    return out


#: Detector settings used by :func:`benchmark` (none of these exact fields is used in training).
REGIMES: dict[str, Detector] = {
    "dark sky, read-noise limited": Detector(sky=30.0, gain=2.0, read_noise=8.0),
    "typical CCD frame": Detector(sky=150.0, gain=1.0, read_noise=5.0),
    "bright sky (moon / city)": Detector(sky=800.0, gain=1.5, read_noise=5.0),
}


def benchmark(
    methods: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    seeds: tuple[int, ...] = (0, 1, 2),
    shape: tuple[int, int] = (512, 512),
    n_stars: int = 600,
    fwhm: float = 3.0,
) -> pd.DataFrame:
    """Evaluate methods on simulated star fields in every :data:`REGIMES` setting.

    Returns:
        One row per (regime, seed, method); average with
        ``result.groupby(["regime", "method"]).mean(numeric_only=True)``.
    """
    from .simulate import star_field

    frames = []
    for regime, det in REGIMES.items():
        for seed in seeds:
            clean, cat = star_field(shape, n_stars=n_stars, fwhm=fwhm, rng=seed)
            noisy = det.observe(clean, rng=1000 + seed)
            res = evaluate(clean, noisy, cat, det, methods, fwhm=fwhm).reset_index()
            res.insert(0, "seed", seed)
            res.insert(0, "regime", regime)
            frames.append(res)
    return pd.concat(frames, ignore_index=True)
