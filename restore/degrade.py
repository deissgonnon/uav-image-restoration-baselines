"""Synthetic degradations. Inputs and outputs are float32 RGB images in [0, 1]."""

from __future__ import annotations

import numpy as np


def oblique_depth(h: int, w: int, near: float = 0.3, far: float = 1.0) -> np.ndarray:
    """Relative depth for an oblique drone view: the top of the frame is farther away than the bottom."""
    rows = np.linspace(far, near, h, dtype=np.float32)[:, None]
    return np.repeat(rows, w, axis=1)


def add_fog(img: np.ndarray, beta: float = 1.6, airlight: float = 0.85,
            depth: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Atmospheric scattering model  I = J * t + A * (1 - t),  t = exp(-beta * depth).

    Returns the foggy image and the true transmission map (useful to check a dehazing method).
    """
    if depth is None:
        depth = oblique_depth(*img.shape[:2])
    t = np.exp(-beta * depth).astype(np.float32)[..., None]
    A = np.array([airlight, airlight, min(1.0, airlight + 0.05)], dtype=np.float32)  # slightly blue-grey sky light
    return np.clip(img * t + A * (1 - t), 0, 1), t[..., 0]


def add_low_light(img: np.ndarray, gamma: float = 2.2, gain: float = 0.45, shot: float = 0.01,
                  read: float = 0.01, seed: int = 0) -> np.ndarray:
    """Dark exposure plus camera noise: signal-dependent shot noise and constant read noise."""
    rng = np.random.default_rng(seed)
    dark = gain * np.power(img, gamma)
    noise = rng.normal(0, 1, img.shape).astype(np.float32) * np.sqrt(shot * dark + read ** 2)
    return np.clip(dark + noise, 0, 1).astype(np.float32)


def add_noise(img: np.ndarray, sigma: float = 25 / 255, seed: int = 0) -> np.ndarray:
    """Additive white Gaussian noise (sigma 25/255 is a standard denoising benchmark level)."""
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape).astype(np.float32), 0, 1)


DEGRADATIONS = {
    "fog": lambda im: add_fog(im)[0],
    "low_light": add_low_light,
    "noise": add_noise,
}
