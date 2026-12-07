"""The excess-green index and the threshold that turns it into a plant mask."""
from __future__ import annotations

import numpy as np

# A pixel darker than this in every channel carries no usable colour: the index divides by the
# brightness, so in near-black pixels it is noise. This also removes the black padding around a rotated plot.
DARK = 30


def valid_mask(bgr: np.ndarray, dark: int = DARK) -> np.ndarray:
    """True where the pixel is bright enough for its colour to mean something."""
    return bgr.max(axis=2) >= dark


def excess_green(bgr: np.ndarray) -> np.ndarray:
    """ExG = 2g - r - b on chromatic coordinates (each channel divided by the sum of the three).

    Pure green gives 2, grey gives 0, pure red or blue gives -1. Returns float32, same height and width.
    """
    f = bgr.astype(np.float32)
    total = f.sum(axis=2)
    total[total == 0] = 1.0
    return (2.0 * f[..., 1] - f[..., 2] - f[..., 0]) / total


def robust_sigma(values: np.ndarray, centre: float) -> float:
    """Standard deviation estimated from the median absolute deviation, so the plants do not inflate it."""
    return float(1.4826 * np.median(np.abs(values - centre)))


def soil_threshold(exg: np.ndarray, valid: np.ndarray, k: float, min_offset: float) -> float:
    """A threshold measured from the picture itself.

    Soil is most of any early-stage picture, so the median of the index is the soil's value and the
    spread around it is the soil's spread. A pixel counts as plant when it is `k` soil-sigmas greener
    than the soil, and never less than `min_offset` greener. This follows a colour cast or a change of
    camera, which a fixed number would not.
    """
    v = exg[valid]
    if v.size == 0:
        return float("inf")
    med = float(np.median(v))
    return med + max(k * robust_sigma(v, med), min_offset)


def otsu_threshold(exg: np.ndarray, valid: np.ndarray, bins: int = 512) -> float:
    """Otsu's threshold on the index over the valid pixels."""
    v = exg[valid]
    if v.size == 0:
        return float("inf")
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return hi
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    p = hist.astype(np.float64) / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m = np.cumsum(p * centres)
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m[-1] * w0 - m) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = -1.0
    return float(edges[int(np.argmax(between)) + 1])


def plant_mask(bgr: np.ndarray, mode: str = "soil", k: float = 4.0, min_offset: float = 0.04):
    """Return (mask, exg, valid, threshold). `mode` is "soil" or "otsu"."""
    valid = valid_mask(bgr)
    exg = excess_green(bgr)
    if mode == "soil":
        t = soil_threshold(exg, valid, k, min_offset)
    elif mode == "otsu":
        t = otsu_threshold(exg, valid)
    else:
        raise ValueError(f"unknown threshold mode: {mode}")
    return (exg > t) & valid, exg, valid, t
