import numpy as np

from noise2stars import remove_banding, segment_sources
from noise2stars.evaluate import completeness_at_fixed_false_positives, evaluate, find_peaks
from noise2stars.segment import match
from noise2stars.simulate import moffat, star_field


def test_moffat_is_normalised():
    assert np.isclose(moffat((41, 41), 20.3, 19.6, 3.0).sum(), 1.0)


def test_star_field_catalogue():
    clean, cat = star_field((128, 128), n_stars=50, n_galaxies=1, rng=0)
    assert len(cat) == 50 and cat.attrs["galaxies"].shape == (1, 3)
    assert clean.sum() > cat.flux.sum() * 0.9


def test_segmentation_finds_bright_stars(field):
    clean, cat, det, noisy = field
    seg = segment_sources(noisy, threshold=3.0)
    bright = cat[cat.flux > 2000]
    hits = match(bright[["x", "y"]].to_numpy(), seg.catalog[["x", "y"]].to_numpy(), radius=2.5)
    assert (hits >= 0).mean() > 0.9
    assert seg.labels.max() == seg.n_sources


def test_completeness_metric_is_perfect_on_clean_image(field):
    clean, cat, det, _ = field
    peaks = find_peaks(clean + det.sky, sky=det.sky)
    strong = cat[cat.flux > 500].reset_index(drop=True)
    comp, found = completeness_at_fixed_false_positives(peaks, strong, n_false=10**6)
    assert comp > 0.95 and found.dtype == bool


def test_evaluate_reports_every_method(field):
    clean, cat, det, noisy = field
    res = evaluate(clean, noisy, cat, det, {"identity": lambda z: z})
    assert list(res.index) == ["noisy", "identity"]
    np.testing.assert_allclose(res.loc["noisy"], res.loc["identity"])
    assert 0.8 < res.loc["noisy", "residual_noise"] < 1.2


def test_remove_banding_removes_row_offsets(rng):
    img = rng.normal(100, 5, (200, 300))
    stripes = rng.normal(0, 3, 200)[:, None]
    out = remove_banding(img + stripes)
    assert np.std(np.median(out, axis=1)) < 0.5
    assert abs(np.median(out) - 100) < 1
