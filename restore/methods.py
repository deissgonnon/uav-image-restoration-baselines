"""Classical (non-learned) restoration methods.

All functions take and return float32 RGB images in [0, 1], so they can be chained and compared
with the same metrics.
"""

from __future__ import annotations

import cv2
import numpy as np


def _to_u8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def _to_f32(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


# ---------------------------------------------------------------- dehazing: dark channel prior


def dark_channel(img: np.ndarray, patch: int = 15) -> np.ndarray:
    """Per-pixel minimum over the colour channels, then a minimum filter over a patch."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(img.min(axis=2), kernel)


def estimate_airlight(img: np.ndarray, dark: np.ndarray, top: float = 0.001) -> np.ndarray:
    """Average colour of the input at the haziest pixels (brightest 0.1 % of the dark channel)."""
    n = max(1, int(dark.size * top))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    return img.reshape(-1, 3)[idx].mean(axis=0)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 40, eps: float = 1e-3) -> np.ndarray:
    """Edge-preserving smoothing of `src` that follows the edges of `guide` (He et al., 2010)."""
    box = lambda x: cv2.boxFilter(x, -1, (radius, radius))  # noqa: E731
    mean_i, mean_p = box(guide), box(src)
    cov_ip = box(guide * src) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def dehaze_dcp(img: np.ndarray, patch: int = 15, omega: float = 0.95, t_min: float = 0.1,
               return_transmission: bool = False):
    """Single-image dehazing with the dark channel prior (He, Sun & Tang, CVPR 2009)."""
    A = estimate_airlight(img, dark_channel(img, patch))
    t = 1 - omega * dark_channel(img / np.maximum(A, 1e-6), patch)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    t = np.clip(guided_filter(gray, t.astype(np.float32)), t_min, 1)
    out = np.clip((img - A) / t[..., None] + A, 0, 1).astype(np.float32)
    return (out, t) if return_transmission else out


# ---------------------------------------------------------------- contrast and low light


def clahe(img: np.ndarray, clip: float = 2.0, tiles: int = 8) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization on the lightness channel only."""
    lab = cv2.cvtColor(_to_u8(img), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return _to_f32(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def auto_gamma(img: np.ndarray, target: float = 0.45) -> np.ndarray:
    """Global gamma chosen so that the mean brightness moves to `target`."""
    mean = float(np.clip(img.mean(), 1e-4, 0.999))
    gamma = np.log(target) / np.log(mean)
    return np.power(np.clip(img, 0, 1), gamma).astype(np.float32)


def retinex_msr(img: np.ndarray, sigmas: tuple[float, ...] = (15, 80, 250)) -> np.ndarray:
    """Multi-scale Retinex: subtract a blurred (illumination) estimate in log space at several scales,
    then stretch the result back to [0, 1] per channel (1st-99th percentile)."""
    x = img.astype(np.float32) + 1e-3
    log_x = np.log(x)
    msr = np.zeros_like(x)
    for s in sigmas:
        msr += log_x - np.log(cv2.GaussianBlur(x, (0, 0), s) + 1e-3)
    msr /= len(sigmas)
    lo, hi = np.percentile(msr, (1, 99), axis=(0, 1))
    return np.clip((msr - lo) / (hi - lo + 1e-6), 0, 1).astype(np.float32)


# ---------------------------------------------------------------- denoising


def gaussian_blur(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigma)


def bilateral(img: np.ndarray, d: int = 7, sigma_color: float = 0.12, sigma_space: float = 5) -> np.ndarray:
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def nl_means(img: np.ndarray, h: float = 12) -> np.ndarray:
    """Non-local means (Buades et al., 2005): averages similar patches from across the image."""
    return _to_f32(cv2.fastNlMeansDenoisingColored(_to_u8(img), None, h, h, 7, 21))


# ---------------------------------------------------------------- which methods to try per degradation

METHODS = {
    "fog": {
        "CLAHE": clahe,
        "Dark channel prior": dehaze_dcp,
        "DCP + CLAHE": lambda im: clahe(dehaze_dcp(im), clip=1.5),
    },
    "low_light": {
        "Auto gamma": auto_gamma,
        "CLAHE": clahe,
        "Retinex (MSR)": retinex_msr,
        "Auto gamma + NL-means": lambda im: nl_means(auto_gamma(im), h=8),
    },
    "noise": {
        "Gaussian blur": gaussian_blur,
        # strengths set for sigma = 25/255, the noise level used in the benchmark
        "Bilateral": lambda im: bilateral(im, d=9, sigma_color=0.3),
        "NL-means": lambda im: nl_means(im, h=20),
    },
}
