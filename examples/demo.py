"""Denoise a real CCD frame of the globular cluster M13 and find its stars.

Run:  python examples/demo.py      (writes demo_output/m13_demo.png)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from noise2stars import Denoiser, example_image, segment_sources

frame, stack = example_image()  # one 5-s exposure, and the average of five
denoised = Denoiser()(frame)

sky = frame < np.percentile(frame, 50)
print(f"background noise - single frame: {frame[sky].std():.1f} ADU, denoised: {denoised[sky].std():.1f} ADU")

# instance segmentation: every star (or blend) becomes one labelled region with a catalogue row
sources = segment_sources(frame, threshold=3.0)
print(f"{sources.n_sources} sources above 3 sigma; brightest:")
print(sources.catalog.sort_values("flux", ascending=False).head().round(2).to_string(index=False))

lo, hi = np.percentile(frame, [25, 99.8])
fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), constrained_layout=True)
for ax, (title, img) in zip(axes, [("Single 5 s exposure", frame), ("Noise2Void (same exposure)", denoised),
                                   ("Average of 5 exposures", stack)], strict=True):
    ax.imshow(np.arcsinh(10 * np.clip((img - lo) / (hi - lo), 0, 1)), cmap="gray", origin="lower")
    ax.set_title(title)
    ax.set_axis_off()
out = Path("demo_output")
out.mkdir(exist_ok=True)
fig.savefig(out / "m13_demo.png", dpi=110)
print(f"figure -> {out / 'm13_demo.png'}")
