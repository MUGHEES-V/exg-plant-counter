"""Find the sown rows from the detections alone, and keep the detections that sit on them.

Crops are sown in straight parallel rows and weeds are not. Seen along the row direction, the plants
pile up at a few positions and the weeds spread out. So: try every direction, keep the one where the
positions pile up most, and call the piles rows.
"""
from __future__ import annotations

import numpy as np

MIN_POINTS = 8      # with fewer detections there is no row structure to find


def _positions(points: np.ndarray, angle_deg: float) -> np.ndarray:
    """Distance of each point from a line through the origin at `angle_deg`, signed."""
    a = np.deg2rad(angle_deg)
    return -points[:, 0] * np.sin(a) + points[:, 1] * np.cos(a)


def _piling(pos: np.ndarray, bin_width: float) -> float:
    """How concentrated the positions are: the sum of squared bin shares. 1 means one single line."""
    lo = pos.min()
    counts = np.bincount(((pos - lo) / bin_width).astype(np.int64))
    share = counts / counts.sum()
    return float((share ** 2).sum())


def find_rows(points: np.ndarray, size: float, row_min: float = 0.3) -> dict:
    """Return {"angle": degrees, "offsets": [...], "counts": [...]} or {} when no rows can be found.

    `size` is the plant size in pixels. A row is a pile holding at least `row_min` times as many
    plants as the largest pile.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < MIN_POINTS or size <= 0:
        return {}
    best_angle, best = 0.0, -1.0
    for step, span in ((1.0, 90.0), (0.1, 1.0)):          # coarse over every direction, then fine around the best
        for angle in np.arange(best_angle - span, best_angle + span + step / 2, step):
            s = _piling(_positions(points, angle), size)
            if s > best:
                best, best_angle = s, float(angle)
    pos = _positions(points, best_angle)

    # Piles: take the fullest half-size bin (with its two neighbours), call it a row, blank out one
    # plant size either side, and repeat until what is left is too thin to be a row.
    half = size / 2.0
    lo = pos.min()
    counts = np.bincount(((pos - lo) / half).astype(np.int64)).astype(np.float64)
    smooth = np.convolve(counts, [1.0, 1.0, 1.0], mode="same")
    offsets, sizes = [], []
    first = None
    while True:
        b = int(np.argmax(smooth))
        if smooth[b] <= 0 or (first is not None and smooth[b] < row_min * first):
            break
        centre = lo + (b + 0.5) * half
        members = pos[np.abs(pos - centre) <= size]
        if first is None:
            first = smooth[b]
        offsets.append(float(np.median(members)))
        sizes.append(int(len(members)))
        smooth[max(0, b - 2):b + 3] = 0
    keep = np.argsort(offsets)
    return {
        "angle": best_angle,
        "offsets": [offsets[i] for i in keep],
        "counts": [sizes[i] for i in keep],
    }


def near_rows(points: np.ndarray, rows: dict, tolerance: float) -> np.ndarray:
    """True for each point within `tolerance` pixels of a row line. With no rows found, every point is kept."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not rows or not rows.get("offsets"):
        return np.ones(len(points), dtype=bool)
    pos = _positions(points, rows["angle"])
    offsets = np.asarray(rows["offsets"])
    return np.abs(pos[:, None] - offsets[None, :]).min(axis=1) <= tolerance
