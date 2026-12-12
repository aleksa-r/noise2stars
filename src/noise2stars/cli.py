"""Command-line interface: ``noise2stars denoise | segment | benchmark | train | fetch``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _noise_model(args):
    from .noise import NoiseModel

    if args.gain is None:
        return None
    return NoiseModel.from_detector(args.gain, args.read_noise, args.bias)


def _load(path: str, destripe: bool) -> tuple[np.ndarray, object]:
    from .datasets import read_image

    header = None
    if path.lower().endswith((".fits", ".fit", ".fts", ".fits.gz", ".fit.gz")):
        from astropy.io import fits

        with fits.open(path) as hdul:
            header = next((h.header for h in hdul if h.data is not None and h.data.ndim >= 2), None)
    image = read_image(path)
    if destripe:
        from .preprocess import remove_banding

        image = remove_banding(image)
    return image, header


def _write_fits(path: str, data: np.ndarray, header=None) -> None:
    from astropy.io import fits

    hdu = fits.PrimaryHDU(np.asarray(data, dtype=np.float32), header=header)
    hdu.header["HISTORY"] = "Denoised with noise2stars (Noise2Void)"
    hdu.writeto(path, overwrite=True)


def cmd_denoise(args) -> None:
    from .denoise import Denoiser

    image, header = _load(args.image, args.destripe)
    out = Denoiser(args.model, mode=args.mode)(image, noise_model=_noise_model(args))
    target = args.output or str(Path(args.image).with_suffix("")) + "_denoised.fits"
    _write_fits(target, out, header)
    print(f"wrote {target}")


def cmd_segment(args) -> None:
    from .segment import segment_sources

    image, header = _load(args.image, args.destripe)
    detect_on, measure = image, None
    if args.denoise:
        from .denoise import Denoiser

        detect_on = Denoiser(args.model, mode=args.mode)(image, noise_model=_noise_model(args))
        measure = image  # detect on the denoised image, measure fluxes on the original
    seg = segment_sources(
        detect_on,
        threshold=args.threshold,
        fwhm=args.fwhm,
        deblend=not args.no_deblend,
        measure=measure,
        noise_from=image,  # sigma of the original, so the threshold keeps its meaning
    )
    target = args.output or str(Path(args.image).with_suffix("")) + "_sources.csv"
    seg.catalog.to_csv(target, index=False)
    print(f"{seg.n_sources} sources -> {target}")
    if args.labels:
        from astropy.io import fits

        fits.PrimaryHDU(seg.labels.astype(np.int32), header=header).writeto(args.labels, overwrite=True)
        print(f"segmentation map -> {args.labels}")


def cmd_benchmark(args) -> None:
    from .baselines import BASELINES, denoise_baseline
    from .denoise import Denoiser
    from .evaluate import benchmark

    methods = {"noise2void": Denoiser(args.model), "noise2void-bayes": Denoiser(args.model, mode="bayes")}
    methods.update({m: (lambda z, m=m: denoise_baseline(z, m)) for m in BASELINES})
    res = benchmark(methods, seeds=tuple(args.seeds))
    summary = res.groupby(["regime", "method"], sort=False).mean(numeric_only=True).drop(columns="seed")
    with np.printoptions(precision=3):
        print(summary.round(3).to_string())
    if args.output:
        res.to_csv(args.output, index=False)
        print(f"per-field results -> {args.output}")


def cmd_train(args) -> None:
    from .train import TrainConfig, export_onnx, recipe_images, train

    if args.images:
        from .datasets import read_image

        images = [read_image(p) for p in args.images]
    else:
        print("no images given: training on the public recipe data (downloads ~100 MB once)")
        images = recipe_images()
    cfg = TrainConfig(iterations=args.iterations, batch=args.batch)
    net = train(images, cfg, callback=lambda i, loss: print(f"iteration {i:6d}  loss {loss:.4f}", flush=True))
    export_onnx(net, args.output)
    print(f"model -> {args.output}  ({net.train_seconds / 60:.1f} min)")


def cmd_fetch(args) -> None:
    from .datasets import DATASETS, fetch

    names = args.names or sorted(DATASETS)
    for name in names:
        for p in fetch(name):
            print(p)


def _detector_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("detector (optional; otherwise the noise model is estimated from the image)")
    g.add_argument("--gain", type=float, help="electrons per ADU (FITS keyword GAIN)")
    g.add_argument("--read-noise", type=float, default=0.0, help="read noise in ADU")
    g.add_argument("--bias", type=float, default=0.0, help="bias level in ADU, if not subtracted")
    p.add_argument("--model", help="ONNX model (default: the bundled one)")
    p.add_argument("--mode", choices=["fast", "bayes"], default="fast",
                   help="fast: one network pass (default); bayes: probabilistic Noise2Void, 9 passes")
    p.add_argument("--destripe", action="store_true", help="remove row/column banding first")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="noise2stars", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("denoise", help="denoise a FITS/PNG/JPEG/TIFF image -> FITS")
    p.add_argument("image")
    p.add_argument("-o", "--output")
    _detector_args(p)
    p.set_defaults(func=cmd_denoise)

    p = sub.add_parser("segment", help="detect and segment sources -> CSV catalogue")
    p.add_argument("image")
    p.add_argument("-o", "--output")
    p.add_argument("--denoise", action="store_true", help="denoise before detection")
    p.add_argument("--threshold", type=float, default=3.0, help="detection threshold in sigma")
    p.add_argument("--fwhm", type=float, default=3.0, help="star FWHM in pixels")
    p.add_argument("--no-deblend", action="store_true")
    p.add_argument("--labels", help="also write the segmentation map to this FITS file")
    _detector_args(p)
    p.set_defaults(func=cmd_segment)

    p = sub.add_parser("benchmark", help="compare Noise2Void with classical denoisers on simulated skies")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--model")
    p.add_argument("-o", "--output", help="CSV with per-field results")
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("train", help="train your own model (needs PyTorch: pip install 'noise2stars[train]')")
    p.add_argument("images", nargs="*", help="noisy images from your camera (default: public recipe data)")
    p.add_argument("-o", "--output", default="noise2stars_model.onnx")
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("fetch", help="download the public datasets")
    p.add_argument("names", nargs="*")
    p.set_defaults(func=cmd_fetch)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
