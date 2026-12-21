"""Full-reference image quality metrics."""

from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(ref: np.ndarray, out: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (higher is better)."""
    return float(peak_signal_noise_ratio(ref, out, data_range=1.0))


def ssim(ref: np.ndarray, out: np.ndarray) -> float:
    """Structural similarity in [0, 1] (higher is better), computed over the colour channels."""
    return float(structural_similarity(ref, out, data_range=1.0, channel_axis=2))
