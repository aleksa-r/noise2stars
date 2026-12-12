import numpy as np
import pytest

from noise2stars.simulate import Detector, star_field


@pytest.fixture(scope="session")
def field():
    clean, cat = star_field((192, 192), n_stars=120, n_galaxies=2, rng=3)
    det = Detector(sky=100.0, gain=1.0, read_noise=5.0)
    return clean, cat, det, det.observe(clean, rng=4)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(0)
