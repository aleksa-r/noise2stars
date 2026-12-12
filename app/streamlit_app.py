"""Noise2Stars web app - run with:  streamlit run app/streamlit_app.py"""

from __future__ import annotations

import io
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from noise2stars import Denoiser, NoiseModel, example_image, read_image, remove_banding, segment_sources  # noqa: E402
from noise2stars.baselines import BASELINES, denoise_baseline  # noqa: E402
from noise2stars.noise import estimate_noise_model  # noqa: E402
from noise2stars.simulate import Detector, star_field  # noqa: E402

MAX_PIXELS = 4_000_000

st.set_page_config(page_title="Noise2Stars", page_icon="✨", layout="wide")
st.title("✨ Noise2Stars")
st.write(
    "**Clean up noisy telescope images and find the stars in them.** A neural network trained "
    "with *Noise2Void* - it learned to remove noise from noisy images alone, no clean examples "
    "needed - removes the grain, then every star and galaxy is outlined and measured. "
    "Try the example or upload your own FITS, PNG, JPEG or TIFF image."
)


N2V_FAST = "Noise2Void (neural network)"
N2V_BAYES = "Noise2Void, Bayesian mode (slower)"


@st.cache_resource(show_spinner=False)
def _denoiser(mode: str) -> Denoiser:
    return Denoiser(mode=mode)


@st.cache_data(show_spinner=False)
def _example():
    return example_image()


@st.cache_data(show_spinner=False)
def _simulated(seed: int, sky: float):
    clean, cat = star_field((512, 512), n_stars=500, rng=seed)
    det = Detector(sky=sky, gain=1.0, read_noise=5.0)
    return det.observe(clean, rng=seed + 1), clean + sky, cat


@st.cache_data(show_spinner=False)
def _read_upload(data: bytes, name: str) -> np.ndarray:
    suffix = "".join(Path(name).suffixes) or ".fits"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(data)
        tmp.flush()
        return read_image(tmp.name)


@st.cache_data(show_spinner=False)
def _denoise(image: np.ndarray, method: str, gain: float | None, read_noise: float) -> tuple[np.ndarray, float]:
    model = NoiseModel.from_detector(gain, read_noise) if gain else estimate_noise_model(image)
    t0 = time.time()
    if method in (N2V_BAYES, N2V_FAST):
        out = _denoiser("bayes" if method == N2V_BAYES else "fast")(image, noise_model=model)
    else:
        out = denoise_baseline(image, method, model)
    return out, time.time() - t0


@st.cache_data(show_spinner=False)
def _segment(image: np.ndarray, threshold: float, fwhm: float, measure: np.ndarray, noise_from: np.ndarray):
    seg = segment_sources(image, threshold=threshold, fwhm=fwhm, measure=measure, noise_from=noise_from)
    return seg.labels, seg.catalog


def to_display(image: np.ndarray, lo: float, hi: float, stretch: str) -> np.ndarray:
    """Map an image to 0..255 with the same limits for every panel (a fair comparison)."""
    x = np.clip((np.nan_to_num(image, nan=lo) - lo) / max(hi - lo, 1e-12), 0, 1)
    if stretch == "asinh (shows faint detail)":
        x = np.arcsinh(10 * x) / np.arcsinh(10)
    elif stretch == "log":
        x = np.log1p(100 * x) / np.log1p(100)
    return (255 * x).astype(np.uint8)


def overlay(gray: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Colour each detected source's outline on top of the grey image."""
    from skimage.segmentation import find_boundaries

    rgb = np.repeat(gray[..., None], 3, axis=2).astype(float)
    rng = np.random.default_rng(0)
    palette = rng.uniform(80, 255, (labels.max() + 1, 3))
    palette[:, 1] = np.maximum(palette[:, 1], 160)
    edge = find_boundaries(labels, mode="inner")
    rgb[edge] = palette[labels[edge]]
    return rgb.astype(np.uint8)


with st.sidebar:
    st.header("1. Image")
    source = st.radio(
        "Choose an image",
        ["Example: star cluster M13", "Simulated star field (with answer key)", "Upload your own"],
    )
    reference, reference_label, truth = None, "", None  # truth: star catalogue of a simulation
    if source.startswith("Example"):
        image, reference = _example()
        reference_label = "Average of 5 exposures (for comparison)"
        st.caption("A single 5-second CCD exposure of the globular cluster M13. Data: Astropy tutorials.")
    elif source.startswith("Simulated"):
        sky = st.select_slider("Sky brightness", [30.0, 150.0, 800.0], value=150.0)
        seed = st.number_input("Random field", 0, 999, 7)
        image, reference, truth = _simulated(int(seed), sky)
        reference_label = "Noise-free truth"
    else:
        types = ["fits", "fit", "fts", "gz", "png", "jpg", "jpeg", "tif", "tiff"]
        up = st.file_uploader("FITS, PNG, JPEG or TIFF", type=types)
        if up is None:
            st.info("Upload an image to continue. Raw or calibrated single exposures work best.")
            st.stop()
        image = _read_upload(up.getvalue(), up.name)
        if image.size > MAX_PIXELS:
            f = int(np.ceil(np.sqrt(image.size / MAX_PIXELS)))
            st.warning(f"Large image: showing the central {MAX_PIXELS / 1e6:.0f}-megapixel region.")
            h, w = image.shape
            ch, cw = h // f, w // f
            image = image[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]

    st.header("2. Denoise")
    method = st.selectbox(
        "Method",
        [N2V_FAST, N2V_BAYES, *BASELINES],
        help="Bayesian mode blends the network's guess with each pixel's own value according to how "
        "sure the network is: a little sharper on clean, well-calibrated data. The others are classical "
        "filters, for comparison.",
    )
    destripe = st.checkbox("Remove row/column banding", help="Subtracts stripe patterns left by camera readout.")
    with st.expander("Camera details (optional)"):
        st.caption("If you know them, the noise model is exact instead of estimated from the image.")
        gain = st.number_input("Gain (electrons per ADU, 0 = estimate)", 0.0, 100.0, 0.0, 0.1)
        read_noise = st.number_input("Read noise (ADU)", 0.0, 1000.0, 0.0, 0.5)

    st.header("3. Find sources")
    threshold = st.slider("Detection threshold (sigma)", 1.5, 10.0, 3.0, 0.5)
    fwhm = st.slider("Star size, FWHM (pixels)", 1.5, 8.0, 3.0, 0.5)

    st.header("Display")
    stretch = st.selectbox("Brightness scale", ["asinh (shows faint detail)", "linear", "log"])
    zoom = st.select_slider("Zoom", [1, 2, 4, 8], value=2)

if destripe:
    image = remove_banding(image)

with st.spinner("Denoising..."):
    denoised, seconds = _denoise(image, method, gain or None, read_noise)

h, w = image.shape
lo, hi = np.nanpercentile(image, [25, 99.8])
ch, cw = h // zoom, w // zoom
if zoom > 1:
    c1, c2 = st.columns(2)
    cy = c1.slider("Zoom centre: up/down", ch // 2, h - ch // 2, h // 2) if h > ch else h // 2
    cx = c2.slider("Zoom centre: left/right", cw // 2, w - cw // 2, w // 2) if w > cw else w // 2
else:
    cy, cx = h // 2, w // 2
view = (slice(cy - ch // 2, cy - ch // 2 + ch), slice(cx - cw // 2, cx - cw // 2 + cw))

tab_denoise, tab_sources, tab_about = st.tabs(["Before / after", "Stars & galaxies found", "How it works"])

with tab_denoise:
    panels = [("Original", image), (f"Denoised - {method}", denoised)]
    if reference is not None:
        panels.append((reference_label, reference))
    cols = st.columns(len(panels))
    for col, (title, img) in zip(cols, panels, strict=False):
        col.markdown(f"**{title}**")
        col.image(to_display(img[view], lo, hi, stretch), width="stretch")
    model = NoiseModel.from_detector(gain, read_noise) if gain else estimate_noise_model(image)
    sky_noise = np.std(image[view][image[view] < np.nanpercentile(image[view], 50)])
    sky_noise_d = np.std(denoised[view][image[view] < np.nanpercentile(image[view], 50)])
    m1, m2, m3 = st.columns(3)
    m1.metric("Image size", f"{w} x {h} px")
    change = f"{100 * (sky_noise_d / sky_noise - 1):.0f}%"
    m2.metric("Background noise", f"{sky_noise_d:.1f} ADU", change, delta_color="inverse")
    m3.metric("Processing time", f"{seconds:.1f} s")
    noise_desc = (
        f"photon + read noise, Var = {model.a:.3g} x signal + {model.b:.3g}" if not model.is_gaussian
        else f"constant, sigma = {np.sqrt(model.b):.3g} ADU"
    )
    st.caption(f"Noise model used: {noise_desc}.")

    buf = io.BytesIO()
    from astropy.io import fits

    fits.PrimaryHDU(denoised.astype(np.float32)).writeto(buf)
    st.download_button("Download denoised image (FITS)", buf.getvalue(), "denoised.fits", "application/fits")

with tab_sources:
    st.write(
        "Each outlined region is one **source** - a star, a galaxy or a blend of them - found by "
        "*instance segmentation*: pixels clearly brighter than the sky are grouped, and touching "
        "sources are split apart (deblended). Brightness is always measured on the original pixels."
    )
    detect_on = st.radio(
        "Find sources on",
        ["Original image (recommended for faint stars)", "Denoised image (cleaner outlines)"],
        horizontal=True,
        help="For faint, point-like stars a matched filter on the original is already the optimal detector; "
        "the denoised image gives smoother, less fragmented outlines of extended objects. The threshold is "
        "always in units of the original image's noise, so it means the same in both cases.",
    )
    with st.spinner("Detecting sources..."):
        source_img = image if detect_on.startswith("Original") else denoised
        labels, catalog = _segment(source_img, threshold, fwhm, measure=image, noise_from=image)
    left, right = st.columns([3, 2])
    left.markdown(f"**{len(catalog)} sources** (outlines drawn on the denoised image)")
    left.image(overlay(to_display(denoised[view], lo, hi, stretch), labels[view]), width="stretch")
    if truth is not None:
        from noise2stars.segment import match

        m = match(catalog[["x", "y"]].to_numpy(), truth[["x", "y"]].to_numpy(), radius=2.5)
        right.write(
            f"Answer key: **{int((m >= 0).sum())}** of the {len(truth)} simulated stars recovered; "
            f"{int((m < 0).sum())} other detections (galaxies, blends or noise peaks). Many simulated stars "
            "are far too faint to be seen at all."
        )
    right.markdown("**Source catalogue** (flux in ADU, sizes in pixels)")
    right.dataframe(catalog.round(2), width="stretch", height=420, hide_index=True)
    right.download_button("Download catalogue (CSV)", catalog.to_csv(index=False), "sources.csv", "text/csv")

with tab_about:
    st.markdown((Path(__file__).parent / "about.md").read_text(encoding="utf-8"))
    bench = Path(__file__).resolve().parents[1] / "docs" / "benchmark.csv"
    if bench.exists():
        st.dataframe(pd.read_csv(bench), width="stretch")
