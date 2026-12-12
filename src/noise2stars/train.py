"""Self-supervised Noise2Void training (Krull, Buchholz & Jug, CVPR 2019).

No clean images are needed. In every training patch a small fraction of pixels is
hidden (replaced by a random neighbour) and the network is asked to predict their
original noisy values from the surrounding pixels only. Because noise is independent
from pixel to pixel while real signal (stars, nebulae, galaxies) is spatially correlated,
the best the network can do is predict the *signal*, i.e. denoise.

The network also predicts how *uncertain* each prediction is (probabilistic Noise2Void,
in the spirit of Laine et al., NeurIPS 2019, and Krull et al., 2020). It is trained with
the Gaussian negative log-likelihood of the hidden pixel, whose variance is the predicted
signal uncertainty plus the known noise variance. At inference the uncertainty decides how
much to trust the neighbourhood versus the pixel's own measurement - essential for stars,
which are only a few pixels wide and cannot be fully predicted from their surroundings.

Training runs on CPU in minutes for the default small network; requires PyTorch
(``pip install 'noise2stars[train]'``).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .noise import NoiseModel, anscombe, estimate_noise_model, stretch, stretched_noise_var

REAL_TRAINING_SETS = ("m13", "horsehead", "galactic-center", "sa112")


@dataclass(frozen=True)
class TrainConfig:
    patch: int = 64
    batch: int = 32
    iterations: int = 3000
    lr: float = 4e-4
    mask_fraction: float = 0.015
    neighbourhood: int = 5
    width: int = 16
    depth: int = 3
    seed: int = 0


def prepare(image: np.ndarray, model: NoiseModel | None = None) -> np.ndarray:
    """Map an image to the domain the network works in: Anscombe transform (noise ~1),
    background at zero, bright values compressed by :func:`~noise2stars.noise.stretch`."""
    filled = np.nan_to_num(image, nan=float(np.nanmedian(image)))
    y = anscombe(filled, model or estimate_noise_model(filled))
    return stretch(y - np.median(y)).astype(np.float32)


def _random_patches(images: Sequence[np.ndarray], n: int, size: int, rng) -> np.ndarray:
    out = np.empty((n, 1, size, size), np.float32)
    weights = np.array([im.size for im in images], float)
    which = rng.choice(len(images), n, p=weights / weights.sum())
    for k, i in enumerate(which):
        im = images[i]
        r = rng.integers(0, im.shape[0] - size + 1)
        c = rng.integers(0, im.shape[1] - size + 1)
        p = im[r:r + size, c:c + size]
        p = np.rot90(p, rng.integers(4))
        if rng.random() < 0.5:
            p = p[:, ::-1]
        out[k, 0] = p
    return out


def blind_spot_mask(batch: np.ndarray, fraction: float, hood: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Return (masked_input, mask): selected pixels replaced by a random neighbour."""
    n, _, h, w = batch.shape
    k = max(1, int(fraction * h * w))
    masked = batch.copy()
    mask = np.zeros_like(batch, dtype=bool)
    half = hood // 2
    for i in range(n):
        rr = rng.integers(0, h, k)
        cc = rng.integers(0, w, k)
        dr = rng.integers(-half, half + 1, k)
        dc = rng.integers(-half, half + 1, k)
        same = (dr == 0) & (dc == 0)
        dr[same] = 1  # never copy the pixel onto itself
        nr = np.clip(rr + dr, 0, h - 1)
        nc = np.clip(cc + dc, 0, w - 1)
        masked[i, 0, rr, cc] = batch[i, 0, nr, nc]
        mask[i, 0, rr, cc] = True
    return masked, mask


def train(
    images: Sequence[np.ndarray | tuple[np.ndarray, NoiseModel]],
    config: TrainConfig | None = None,
    callback: Callable[[int, float], None] | None = None,
):
    """Train a Noise2Void U-Net on raw (noisy) images and return the PyTorch model.

    Args:
        images: 2-D arrays in raw detector units (e.g. FITS data). Several images from the
            same instrument help; a single large image also works. Pass ``(image, NoiseModel)``
            pairs when the detector gain and read noise are known.
        config: Training hyper-parameters.
        callback: Called as ``callback(iteration, loss)`` every 100 iterations (``loss`` is
            the running negative log-likelihood; lower is better, it can be negative).
    """
    import torch

    from .unet import UNet

    cfg = config or TrainConfig()
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    data = [prepare(*im) if isinstance(im, tuple) else prepare(im) for im in images]
    data = [d for d in data if min(d.shape) >= cfg.patch]
    if not data:
        raise ValueError(f"images must be at least {cfg.patch} x {cfg.patch} pixels")

    net = UNet(width=cfg.width, depth=cfg.depth)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iterations)
    net.train()
    t0, running = time.time(), 0.0
    for it in range(1, cfg.iterations + 1):
        clean_in = _random_patches(data, cfg.batch, cfg.patch, rng)
        masked, mask = blind_spot_mask(clean_in, cfg.mask_fraction, cfg.neighbourhood, rng)
        x = torch.from_numpy(masked)
        target = torch.from_numpy(clean_in)
        m = torch.from_numpy(mask)
        mean, logvar = net(x)
        y = target[m]
        total_var = logvar[m].exp() + stretched_noise_var(y)
        loss = 0.5 * ((y - mean[m]) ** 2 / total_var + total_var.log()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        value = loss.item()
        running = 0.98 * running + 0.02 * value if it > 1 else value
        if callback and it % 100 == 0:
            callback(it, running)
    net.eval()
    net.train_seconds = time.time() - t0  # type: ignore[attr-defined]
    return net


def recipe_images(n_synthetic: int = 12, seed: int = 0, real: Sequence[str] = REAL_TRAINING_SETS) -> list[np.ndarray]:
    """Training images of the bundled model: public real frames plus simulated star fields.

    Real frames teach the network what genuine telescope data look like (nebulae,
    crowded clusters, plate grain); simulated fields cover a wide range of seeing, sky level
    and detector gain. Benchmark fields use different random seeds than these.
    """
    from .datasets import load
    from .simulate import Detector, star_field

    images = [im for name in real for im in load(name)]
    rng = np.random.default_rng(10_000 + seed)
    for _ in range(n_synthetic):
        clean, _ = star_field(
            (512, 512),
            n_stars=int(rng.integers(150, 1500)),
            fwhm=float(rng.uniform(2.0, 5.0)),
            n_galaxies=int(rng.integers(0, 12)),
            rng=rng,
        )
        det = Detector(
            sky=float(rng.uniform(20, 500)), gain=float(rng.uniform(0.5, 4)), read_noise=float(rng.uniform(3, 12))
        )
        images.append(det.observe(clean, rng))
    return images


def export_onnx(net, path: str) -> None:
    """Export a trained network to ONNX with dynamic height/width."""
    import torch

    dummy = torch.zeros(1, 1, 64, 64)
    axes = {2: "height", 3: "width"}
    torch.onnx.export(
        net, dummy, path, input_names=["image"], output_names=["mean", "logvar"],
        dynamic_axes={"image": axes, "mean": axes, "logvar": axes},
        opset_version=17, dynamo=False,
    )
