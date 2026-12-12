import numpy as np
import pytest

from noise2stars.noise import NoiseModel, anscombe, estimate_noise_model, inverse_anscombe, stretch, unstretch
from noise2stars.simulate import Detector


def test_estimates_poisson_gaussian_slope_on_a_ramp():
    ramp = np.tile(np.linspace(0, 5000, 600), (400, 1))
    model = estimate_noise_model(Detector(sky=50, gain=2.0, read_noise=3.0).observe(ramp, rng=0))
    assert model.a == pytest.approx(0.5, rel=0.1)


def test_falls_back_to_sky_noise_on_a_sky_dominated_image(field):
    *_, det, noisy = field
    model = estimate_noise_model(noisy)
    assert model.is_gaussian
    assert np.sqrt(model.b) == pytest.approx(det.sky_sigma, rel=0.1)


def test_anscombe_stabilises_variance(rng):
    model = NoiseModel(1.0, 25.0)
    for level in (50, 500, 5000):
        x = rng.poisson(level, 50_000) + rng.normal(0, 5, 50_000)
        assert np.std(anscombe(x, model)) == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("model", [NoiseModel(1.0, 25.0), NoiseModel(0.0, 9.0)])
def test_transforms_invert(model):
    x = np.linspace(10, 1e4, 50)
    np.testing.assert_allclose(inverse_anscombe(anscombe(x, model), model), x, rtol=1e-9)
    np.testing.assert_allclose(unstretch(stretch(x)), x, rtol=1e-9)


def test_from_detector():
    m = NoiseModel.from_detector(gain=2.0, read_noise=4.0, bias=100.0)
    assert (m.a, m.b) == (0.5, 16.0 - 50.0)
    with pytest.raises(ValueError):
        NoiseModel.from_detector(0, 1)
