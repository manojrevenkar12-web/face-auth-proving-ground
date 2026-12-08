"""Classical image measures: capture quality and presentation-attack cues, no learning involved.

These run in well under a millisecond per image and explain themselves: a capture is too dark, too blurred,
too flat; an image carries a periodic pattern a live face cannot (halftone dots, a screen's pixel grid).
"""

from __future__ import annotations

import cv2
import numpy as np

QUALITY = ("brightness", "contrast", "sharpness", "clipped", "centre_offset")
PAD_FEATURES = (
    "hf_energy",
    "periodic_peak",
    "dynamic_range",
    "saturation_std",
    "lbp_entropy",
    "sharpness",
    "specular",
    "edge_density",
)


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


def quality(img: np.ndarray) -> np.ndarray:
    g = _gray(img)
    n = g.shape[0]
    c = g[n // 4 : 3 * n // 4, n // 4 : 3 * n // 4]  # the face region after alignment
    lap = cv2.Laplacian(c, cv2.CV_32F)
    # where the bright mass sits relative to the centre: a face out of frame pulls it sideways
    w = np.clip(g - g.mean(), 0, None) + 1e-6
    yy, xx = np.mgrid[0:n, 0:n] / n - 0.5
    off = float(np.hypot((w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()))
    return np.array([c.mean(), c.std(), lap.var() * 1000, float(((g < 0.02) | (g > 0.98)).mean()), off], np.float32)


def _lbp_entropy(g: np.ndarray) -> float:
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, np.uint8)
    for bit, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        code |= (g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx] >= c).astype(np.uint8) << bit
    hist = np.bincount(code.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def pad_features(img: np.ndarray) -> np.ndarray:
    g = _gray(img)
    n = g.shape[0]
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean())))
    yy, xx = np.mgrid[0:n, 0:n] - n // 2
    r = np.hypot(yy, xx)
    total = f[r > 1].sum() + 1e-9
    high = f[r > n * 0.28].sum() / total
    band = f[(r > n * 0.18) & (r < n * 0.48)]
    peak = float(band.max() / (np.median(band) + 1e-9))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    lo, hi = np.percentile(g, [1, 99])
    lap = cv2.Laplacian(g, cv2.CV_32F)
    edges = cv2.Canny((g * 255).astype(np.uint8), 40, 120)
    return np.array(
        [
            high,
            np.log(peak),
            hi - lo,
            hsv[..., 1].std(),
            _lbp_entropy(g),
            np.log(lap.var() * 1000 + 1e-6),
            float((g > 0.92).mean()),
            float((edges > 0).mean()),
        ],
        np.float32,
    )


def batch(fn, x: np.ndarray) -> np.ndarray:
    return np.stack([fn(img) for img in x]) if len(x) else np.zeros((0, 0), np.float32)
