# ✨ noise2stars: self-supervised denoising and source segmentation for telescope images

[![CI](https://github.com/aleksa-r/noise2stars/actions/workflows/ci.yml/badge.svg)](https://github.com/aleksa-r/noise2stars/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://noise2stars.streamlit.app)

**Remove the grain from astronomical images with a neural network that never saw a clean
image, then find and measure every star and galaxy.** `noise2stars` trains a U-Net with
*Noise2Void*, a self-supervised method that learns from noisy frames alone. That makes it a
good fit for astronomy, where noise-free ground truth does not exist. The network ships as
a 2 MB ONNX file, so denoising needs neither PyTorch nor a GPU. It also comes with an honest
benchmark against classical filters and a web app for people who don't write code.

**▶ Try it online, no installation: [noise2stars.streamlit.app](https://noise2stars.streamlit.app)**

![Web app](docs/app_screenshot.png)

## Quick start

```bash
git clone https://github.com/aleksa-r/noise2stars.git
cd noise2stars
pip install -e ".[app]"              # or: conda env create -f environment.yml
streamlit run app/streamlit_app.py   # web app
python examples/demo.py              # denoise a real M13 frame -> demo_output/
python examples/benchmark.py         # reproduce the benchmark table below (~30 s)
```

### Python

```python
from noise2stars import Denoiser, read_image, segment_sources

image = read_image("my_frame.fits")          # FITS, PNG, JPEG or TIFF
clean = Denoiser()(image)                    # same units as the input

sources = segment_sources(image, threshold=3)    # instance segmentation: one label per source
print(sources.n_sources)
sources.catalog.to_csv("sources.csv")        # x, y, flux, area, fwhm, ellipticity
# smoother outlines: detect on the denoised frame, but keep sigma and fluxes from the original
outlines = segment_sources(clean, threshold=3, noise_from=image, measure=image)
```

If you know your camera's gain and read noise, pass them for an exact noise model:
`Denoiser()(image, noise_model=NoiseModel.from_detector(gain=1.3, read_noise=4.5))`.

### Command line

```bash
noise2stars denoise frame.fits                     # -> frame_denoised.fits (header kept)
noise2stars denoise frame.fits --gain 1.3 --read-noise 4.5 --mode bayes
noise2stars segment frame.fits --denoise --labels seg.fits   # -> frame_sources.csv + segmentation map
noise2stars benchmark                              # classical filters vs Noise2Void on simulated skies
noise2stars train my_frames/*.fits -o my_camera.onnx         # fine-tune on your camera (needs PyTorch)
```

## How it works

1. **Noise model.** Camera pixels carry photon (Poisson) noise, which grows with brightness,
   plus constant read noise: `Var = a·signal + b`. The model is estimated from smooth regions
   of the image itself. If the image is mostly sky and the slope cannot be pinned down, it
   falls back to the sky-level noise, which is what matters for faint sources.
2. **Variance stabilisation.** The generalised Anscombe transform makes the noise ≈ 1
   everywhere. An `asinh` compression above 20σ then keeps bright star cores from dominating
   training. Cold or dead pixels (isolated deep holes) are repaired first.
3. **Noise2Void.** During training a few pixels per patch are hidden (replaced by a random
   neighbour) and the network has to predict them from their surroundings. Signal is
   spatially correlated and predictable; noise is not. The best the network can learn is
   therefore the clean signal. No clean targets are involved at any point.
4. **Bayesian mode (optional).** The network also predicts its own uncertainty. In
   `mode="bayes"` every pixel is predicted *blind* (a 3 × 3 grid of masks, 9 passes) and
   combined with the pixel's own measurement, weighted by the two variances. This is a
   probabilistic variant of Noise2Void, in the spirit of Laine et al. (2019). It returns a
   per-pixel uncertainty map as well.
5. **Instance segmentation.** Pixels clearly above the local background (photutils
   `Background2D`, PSF-matched filter) are grouped into sources. Blends are split by
   multi-threshold deblending, as in SExtractor. Each source gets a centroid, flux, area,
   FWHM and ellipticity.

The bundled model (480 k parameters, 8,000 iterations, about 14 minutes on 2 CPU cores) was
trained on 19 megapixels: real frames from four public datasets (below) plus 12 simulated
star fields. Benchmark fields use different random seeds.

## Benchmark: simulated skies with a known answer key

Real images never come with a noise-free version. `noise2stars.simulate` therefore renders
star fields with exact catalogues: Moffat PSF, FWHM 3 px, 600 stars with a power-law
brightness distribution, plus a few extended galaxies. It observes them through a
Poisson + read-noise detector in three regimes: a dark, read-noise-limited sky, a typical
CCD frame and a bright moonlit or urban sky, with three fields each. Averaged over all nine
fields:

| method | residual noise ↓ | completeness ↑ | faint-star flux bias | star size (FWHM ratio) |
|---|---:|---:|---:|---:|
| raw frame (no denoising) | 1.01 | 33.0% | -6% | 1.11 |
| **Noise2Void** (default) | 0.21 | 32.3% | -34% | 1.04 |
| **Noise2Void, Bayesian mode** | **0.18** | 32.4% | -32% | **1.03** |
| Gaussian blur | 0.58 | 32.5% | -7% | 1.14 |
| median filter | 0.67 | 30.9% | -11% | 1.10 |
| wavelet shrinkage | 0.40 | 32.1% | -8% | 1.05 |
| non-local means | 0.21 | 27.8% | -45% | 0.97 |

*Residual noise* is the RMS error against the noise-free image, in units of the sky noise.
*Completeness* is the fraction of all simulated stars found when every method is allowed the
same 26 false detections per field; most stars are simulated far below the detection limit.
*Faint-star flux bias* is the median aperture-flux error for stars at S/N 3–15. Per-regime
numbers are in [docs/benchmark.md](docs/benchmark.md).

What the numbers say:

- **Noise2Void removes about 80% of the noise** (Bayesian mode about 82%). That is two to
  three times better than wavelets or blurring and on par with non-local means. Stars keep
  their size: the measured FWHM ratio is 1.03–1.04, lower than on the raw frame, where noise
  alone inflates the measurement to 1.11. Blurring widens stars further (1.14) and
  non-local means sharpens them artificially (0.97).
- **Denoising does not find more stars.** With the false-alarm rate held fixed, a PSF-matched
  filter on the raw frame is already the optimal detector for isolated point sources, and
  no denoiser beats it. Noise2Void stays within one point of it; non-local means loses five.
- **Faint stars come out about a third too dim.** Like every minimum-error denoiser,
  Noise2Void pulls barely-detectable stars toward the background. The tools therefore
  *measure fluxes on the original pixels* and use the denoised image for display, detection
  maps and segmentation outlines. `segment_sources(..., measure=original)` does this, as do
  the CLI and the app.
- **Bayesian mode** helps a little on data that follow the noise model. On the real M13
  frames below, whose noise has a heavy tail (2.5% of pixels lie 3σ below their
  neighbourhood, twenty times what Gaussian noise would give), the single-pass mode looks
  cleaner. That is why single-pass is the default.

## Real data: globular cluster M13

A single 5-second exposure, the network's output, and the average of all five exposures for
comparison. The denoised frame is not used to choose the display limits.

![M13](docs/m13_demo.png)

Background noise drops from 25.6 to 4.0 ADU, and the cluster's individual stars stand out
in the denoised single exposure. The 5-frame average has less noise than one frame but looks
softer.

## Data

All data are public and downloaded on first use by `noise2stars.datasets` (cached in
`~/.cache/noise2stars`); only a 512 × 512 crop of M13 is bundled.

| name | what | source |
|---|---|---|
| `m13` | five 5-s CCD frames of M13, 1040 × 1392 | [astropy-data](https://github.com/astropy/astropy-data) tutorials (BSD-3) |
| `horsehead` | Horsehead Nebula, digitised photographic plate | astropy-data; Digitized Sky Survey |
| `galactic-center` | 2MASS J/H/K images of the Galactic Centre | astropy-data; 2MASS (IPAC/UMass) |
| `sa112` | reduced R-band CCD image of Landolt field SA112 | [photutils-datasets](https://github.com/astropy/photutils-datasets); Minnesota State University Moorhead |
| `hst-starfield` | simulated noise-free HST WFC3/IR star field | photutils-datasets |

The first four are training data for the bundled model. The benchmark uses simulated fields
only.

## Train your own model

Self-supervised training needs nothing but noisy frames from your camera:

```bash
pip install -e ".[train]"
noise2stars train night1/*.fits night2/*.fits -o my_camera.onnx --iterations 4000
noise2stars denoise frame.fits --model my_camera.onnx
python examples/train_bundled_model.py      # retrains the bundled model with the same recipe
```

Tips: use raw or calibrated single exposures, not stacks or resampled mosaics. Stacking and
resampling correlate the noise between pixels, and Noise2Void then treats that noise as
signal and keeps it. Use `--destripe` if your sensor shows row or column banding.

## Project layout

```
src/noise2stars/
  noise.py        Poisson-Gaussian noise model, Anscombe transform, dynamic-range stretch
  preprocess.py   banding removal, cold-pixel repair
  unet.py         U-Net with mean + log-variance heads (PyTorch)
  train.py        Noise2Void training, recipe data, ONNX export
  denoise.py      ONNX inference: tiling, fast and Bayesian modes
  baselines.py    Gaussian, median, wavelet, non-local means (same transformed domain)
  segment.py      background, detection, deblending, source catalogue (photutils)
  simulate.py     star fields with exact catalogues; Poisson-Gaussian detector
  evaluate.py     residual noise, completeness at fixed false alarms, photometry, FWHM
  datasets.py     public data registry and readers (FITS / PNG / JPEG / TIFF)
  cli.py          command-line interface
app/              Streamlit web app
examples/         demo, benchmark, model training
tests/            pytest suite, including a headless run of the app
```

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest -q
```

## References

- A. Krull, T.-O. Buchholz, F. Jug. *Noise2Void: learning denoising from single noisy images.* CVPR 2019.
- S. Laine, T. Karras, J. Lehtinen, T. Aila. *High-quality self-supervised deep image denoising.* NeurIPS 2019.
- J.-L. Starck, F. Murtagh. *Astronomical Image and Data Analysis*, Springer (generalised Anscombe transform).
- E. Bertin, S. Arnouts. *SExtractor: software for source extraction.* A&AS 117, 1996 (deblending).
- L. Bradley et al. *photutils*, an Astropy package for photometry and source detection.

## License

MIT © Aleksa Radosavčević. The datasets keep their own licences and credits (see *Data*).
