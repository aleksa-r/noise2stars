"""noise2stars - self-supervised denoising and source segmentation for astronomical images."""

from .datasets import example_image, read_image
from .denoise import Denoiser, denoise
from .noise import NoiseModel, estimate_noise_model
from .preprocess import remove_banding
from .segment import Segmentation, segment_sources

__all__ = [
    "Denoiser",
    "NoiseModel",
    "Segmentation",
    "denoise",
    "estimate_noise_model",
    "example_image",
    "read_image",
    "remove_banding",
    "segment_sources",
]
__version__ = "1.0.0"
