from pathlib import Path

import numpy as np
from astropy.io import fits

from noise2stars.cli import main

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_cli_denoise_and_segment(field, tmp_path, capsys):
    *_, noisy = field
    src = tmp_path / "frame.fits"
    fits.PrimaryHDU(noisy.astype(np.float32)).writeto(src)
    main(["denoise", str(src)])
    out = fits.getdata(tmp_path / "frame_denoised.fits")
    assert out.shape == noisy.shape
    main(["segment", str(src), "--denoise", "--labels", str(tmp_path / "labels.fits")])
    assert (tmp_path / "frame_sources.csv").read_text().startswith("label,x,y")
    assert "sources" in capsys.readouterr().out


def test_app_runs_headless():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
    assert "Noise2Stars" in at.title[0].value
    at.sidebar.radio[0].set_value("Simulated star field (with answer key)").run()
    assert not at.exception
