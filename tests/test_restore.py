import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from restore import DEGRADATIONS, METHODS, add_fog, add_low_light, add_noise, dehaze_dcp, psnr, ssim  # noqa: E402
from restore.methods import guided_filter  # noqa: E402


@pytest.fixture(scope="module")
def clean():
    from skimage import data

    return data.coffee()[::2, ::2].astype(np.float32) / 255


def test_degradations_keep_shape_range_and_lower_quality(clean):
    for name, degrade in DEGRADATIONS.items():
        out = degrade(clean)
        assert out.shape == clean.shape and out.dtype == np.float32, name
        assert 0 <= out.min() and out.max() <= 1, name
        assert psnr(clean, out) < 25, name


def test_fog_follows_scattering_model(clean):
    foggy, t = add_fog(clean, beta=1.0, airlight=0.9)
    assert t.min() > 0 and t.max() < 1
    assert t[0].mean() < t[-1].mean()              # top of the frame is farther, so foggier
    assert foggy[0].mean() > clean[0].mean()        # fog brightens distant areas


def test_dark_channel_prior_recovers_transmission(clean):
    foggy, t_true = add_fog(clean)
    out, t_est = dehaze_dcp(foggy, return_transmission=True)
    assert np.abs(t_est - t_true).mean() < 0.08
    assert psnr(clean, out) > psnr(clean, foggy) + 6


@pytest.mark.parametrize("deg", list(METHODS))
def test_best_method_beats_degraded_input(clean, deg):
    bad = DEGRADATIONS[deg](clean)
    scores = [ssim(clean, m(bad)) for m in METHODS[deg].values()]
    assert max(scores) > ssim(clean, bad)
    for m in METHODS[deg].values():
        out = m(bad)
        assert out.shape == clean.shape and out.dtype == np.float32


def test_noise_and_low_light_are_reproducible(clean):
    assert np.array_equal(add_noise(clean, seed=3), add_noise(clean, seed=3))
    assert np.array_equal(add_low_light(clean, seed=3), add_low_light(clean, seed=3))


def test_guided_filter_preserves_constant_image():
    g = np.full((40, 40), 0.5, np.float32)
    assert np.allclose(guided_filter(g, g, radius=5), 0.5, atol=1e-4)
