"""Inference: denoise any astronomical image with the bundled ONNX model (no PyTorch needed)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np

from .noise import (
    NoiseModel,
    anscombe,
    estimate_noise_model,
    inverse_anscombe,
    stretch,
    stretched_noise_var,
    unstretch,
)
from .preprocess import repair_cold_pixels

DEFAULT_MODEL = "n2v_astro.onnx"
MODES = ("fast", "bayes")


class Denoiser:
    """Noise2Void denoiser backed by an ONNX network.

    Pipeline: estimate the detector noise model -> variance-stabilising (Anscombe) transform
    -> dynamic-range compression -> network -> inverse transforms. Large images are processed
    in overlapping tiles.

    Two modes:

    * ``"fast"`` (default): one network pass, the classic Noise2Void output.
    * ``"bayes"``: every pixel is predicted *blind* - hidden from the network, using a
      3 x 3 grid of masks (9 network passes) - together with the network's uncertainty,
      and then combined with the pixel's own measurement, weighted by their variances
      (probabilistic Noise2Void). Slightly lower error and sharper stars on data that
      follow the noise model, and it returns a per-pixel uncertainty map; but it trusts
      the noise model, so frames with heavy-tailed or correlated noise look grainier.

    Args:
        model_path: ONNX file; defaults to the model bundled with the package.
        tile: Tile size in pixels (multiple of 8).
        overlap: Overlap between tiles; their centres are kept to avoid seams.
        mode: ``"fast"`` or ``"bayes"``.
        repair: Replace cold/dead pixels (isolated deep holes) before denoising.
        seed: Seed for the random neighbour used to hide pixels (``"bayes"`` mode).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        tile: int = 512,
        overlap: int = 32,
        mode: str = "fast",
        repair: bool = True,
        seed: int = 0,
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if model_path is None:
            ref = resources.files("noise2stars.models").joinpath(DEFAULT_MODEL)
            with resources.as_file(ref) as p:
                self.session = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        else:
            self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        if tile % 8 or overlap % 8 or overlap * 2 >= tile:
            raise ValueError("tile and overlap must be multiples of 8 with 2*overlap < tile")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.tile, self.overlap, self.mode, self.repair, self.seed = tile, overlap, mode, repair, seed
        self.repaired_pixels = 0

    # -- network ---------------------------------------------------------------------
    def _run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = x.shape
        ph, pw = (-h) % 8, (-w) % 8
        xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect")[None, None].astype(np.float32)
        mean, logvar = self.session.run(None, {"image": xp})
        return mean[0, 0, :h, :w], logvar[0, 0, :h, :w]

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Network ``(mean, logvar)`` for an image already in the network domain (tiled)."""
        h, w = x.shape
        if h <= self.tile and w <= self.tile:
            return self._run(x)
        mean = np.empty_like(x, dtype=np.float32)
        logvar = np.empty_like(x, dtype=np.float32)
        step = self.tile - 2 * self.overlap
        for r in range(0, h, step):
            for c in range(0, w, step):
                r0, c0 = max(r - self.overlap, 0), max(c - self.overlap, 0)
                r1, c1 = min(r + step + self.overlap, h), min(c + step + self.overlap, w)
                m, lv = self._run(x[r0:r1, c0:c1])
                rr1, cc1 = min(r + step, h), min(c + step, w)
                mean[r:rr1, c:cc1] = m[r - r0:rr1 - r0, c - c0:cc1 - c0]
                logvar[r:rr1, c:cc1] = lv[r - r0:rr1 - r0, c - c0:cc1 - c0]
        return mean, logvar

    def blind_predict(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict every pixel with that pixel hidden (3 x 3 grid of masks, 9 passes).

        Hidden pixels are replaced by a random neighbour, exactly as during training.
        """
        rng = np.random.default_rng(self.seed)
        h, w = z.shape
        rows, cols = np.indices((h, w))
        mean = np.empty_like(z, dtype=np.float32)
        logvar = np.empty_like(z, dtype=np.float32)
        for dr in range(3):
            for dc in range(3):
                sel = (rows % 3 == dr) & (cols % 3 == dc)
                rr, cc = rows[sel], cols[sel]
                offr = rng.integers(-2, 3, rr.size)
                offc = rng.integers(-2, 3, rr.size)
                same = (offr == 0) & (offc == 0)
                offr[same] = 1
                masked = z.copy()
                masked[rr, cc] = z[np.clip(rr + offr, 0, h - 1), np.clip(cc + offc, 0, w - 1)]
                m, lv = self.predict(masked)
                mean[sel], logvar[sel] = m[sel], lv[sel]
        return mean, logvar

    # -- public API -------------------------------------------------------------------
    def __call__(
        self, image: np.ndarray, noise_model: NoiseModel | None = None, return_uncertainty: bool = False
    ):
        """Denoise a 2-D image in raw units; returns an array in the same units.

        With ``return_uncertainty=True`` also returns the per-pixel standard deviation of
        the denoised value (same units; ``"bayes"`` mode only, otherwise ``None``).
        """
        img = np.asarray(image, dtype=np.float64)
        if img.ndim != 2:
            raise ValueError("expected a single-channel 2-D image")
        nan = ~np.isfinite(img)
        filled = np.where(nan, np.nanmedian(img), img)
        model = noise_model or estimate_noise_model(filled)
        if self.repair:
            filled, self.repaired_pixels = repair_cold_pixels(filled, model.sigma(np.median(filled)))
        y = anscombe(filled, model)
        offset = np.median(y)
        z = stretch(y - offset).astype(np.float32)
        sigma = None
        if self.mode == "fast":
            post = self.predict(z)[0].astype(np.float64)
        else:
            mean, logvar = self.blind_predict(z)
            prior_var = np.exp(logvar.astype(np.float64))
            noise_var = stretched_noise_var(z.astype(np.float64))
            weight = prior_var / (prior_var + noise_var)  # trust in the pixel's own measurement
            post = mean + weight * (z - mean)
            post_var = prior_var * noise_var / (prior_var + noise_var)
        out = inverse_anscombe(unstretch(post) + offset, model)
        out[nan] = np.nan
        if not return_uncertainty:
            return out
        if self.mode == "bayes":
            # propagate the network-domain posterior sigma through the inverse transforms
            eps = 1e-3
            slope = (inverse_anscombe(unstretch(post + eps) + offset, model) - out) / eps
            sigma = np.abs(slope) * np.sqrt(post_var)
            sigma[nan] = np.nan
        return out, sigma


def denoise(image: np.ndarray, model_path: str | Path | None = None, mode: str = "fast") -> np.ndarray:
    """Convenience wrapper: ``denoise(fits_data)``."""
    return Denoiser(model_path, mode=mode)(image)
