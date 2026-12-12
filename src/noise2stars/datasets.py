"""Public astronomical images used for training, benchmarks and demos.

Files are downloaded on first use from the Astropy project's public data repositories on
GitHub and cached in ``~/.cache/noise2stars`` (override with ``NOISE2STARS_CACHE``).
A small crop of a real CCD frame of the globular cluster M13 ships with the package so the
app and tests work offline.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

_ASTROPY_DATA = "https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/tutorials/FITS-images/"
_ASTROPY_GC = "https://raw.githubusercontent.com/astropy/astropy-data/gh-pages/galactic_center/"
_PHOTUTILS = "https://raw.githubusercontent.com/astropy/photutils-datasets/main/data/"


@dataclass(frozen=True)
class Dataset:
    name: str
    urls: tuple[str, ...]
    description: str
    credit: str
    hdu: int = 0


DATASETS: dict[str, Dataset] = {
    d.name: d
    for d in [
        Dataset(
            "m13",
            tuple(f"{_ASTROPY_DATA}M13_blue_000{i}.fits" for i in range(1, 6)),
            "Five 5-second CCD exposures of globular cluster M13 (blue filter), 1040 x 1392 px.",
            "Astropy tutorials data (astropy/astropy-data, BSD-3-Clause).",
        ),
        Dataset(
            "horsehead",
            (f"{_ASTROPY_DATA}HorseHead.fits",),
            "Horsehead Nebula from a digitised UK Schmidt photographic plate, 893 x 891 px.",
            "Astropy tutorials data (astropy/astropy-data); original from the Digitized Sky Survey.",
        ),
        Dataset(
            "galactic-center",
            tuple(f"{_ASTROPY_GC}gc_2mass_{b}.fits" for b in "jhk"),
            "2MASS J, H and K near-infrared images of the Galactic Centre.",
            "Astropy data (astropy/astropy-data); original from the 2MASS survey (IPAC/UMass).",
        ),
        Dataset(
            "sa112",
            (f"{_PHOTUTILS}SA112-SF1-001R1.fit.gz",),
            "Reduced R-band CCD image of Landolt standard field SA112 SF1, 2048 x 3073 px.",
            "photutils-datasets (astropy/photutils-datasets); observed at Minnesota State University Moorhead.",
        ),
        Dataset(
            "hst-starfield",
            (f"{_PHOTUTILS}hst_wfc3ir_f160w_simulated_starfield.fits",),
            "Simulated noise-free HST WFC3/IR F160W star field, 1000 x 1000 px.",
            "photutils-datasets (astropy/photutils-datasets).",
        ),
    ]
}


def cache_dir() -> Path:
    path = Path(os.environ.get("NOISE2STARS_CACHE", Path.home() / ".cache" / "noise2stars"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url: str, timeout: float = 60.0) -> Path:
    target = cache_dir() / url.rsplit("/", 1)[-1]
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp, "wb") as fh:  # noqa: S310
            fh.write(response.read())
        tmp.replace(target)
    return target


def fetch(name: str) -> list[Path]:
    """Download (once) the files of a dataset and return their local paths."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    return [_download(u) for u in DATASETS[name].urls]


def load(name: str) -> list[np.ndarray]:
    """Download a dataset and return its images as float arrays."""
    hdu = DATASETS[name].hdu
    return [read_image(p, hdu=hdu) for p in fetch(name)]


def read_image(path: str | Path, hdu: int | None = None) -> np.ndarray:
    """Read a FITS file (first 2-D HDU, or ``hdu``) or a PNG/JPEG/TIFF as a 2-D float array.

    Colour images are converted to luminance; 3-D FITS cubes return their first plane.
    """
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".fits", ".fit", ".fts", ".fits.gz", ".fit.gz")):
        from astropy.io import fits

        with fits.open(path) as hdul:
            hdus = [hdul[hdu]] if hdu is not None else hdul
            for h in hdus:
                if h.data is not None and h.data.ndim >= 2:
                    data = np.asarray(h.data, dtype=float)
                    while data.ndim > 2:
                        data = data[0]
                    return data
        raise ValueError(f"no image data in {path}")
    from skimage import io

    img = np.asarray(io.imread(path), dtype=float)
    if img.ndim == 3:
        img = img[..., :3] @ np.array([0.2126, 0.7152, 0.0722]) if img.shape[-1] >= 3 else img[..., 0]
    return img


def example_image() -> tuple[np.ndarray, np.ndarray]:
    """Bundled example: a 5-second CCD frame of M13 (cropped) and the stack of all five frames.

    Returns:
        ``(single_frame, five_frame_mean)``, both 512 x 512 in ADU. The stack has about
        sqrt(5) = 2.2x less noise and serves as a visual reference.
    """
    ref = resources.files("noise2stars.data").joinpath("m13_example.npz")
    with resources.as_file(ref) as p, np.load(p) as z:
        return z["frame"].astype(float), z["stack"].astype(float)
