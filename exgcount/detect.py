"""From a picture to one point per plant: index, threshold, clean-up, a watershed split of merged blobs.

Every size in here is relative to the plant size measured from the picture itself, so the same
settings apply whether a plant is 25 pixels across or 110.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .index import plant_mask
from .rows import find_rows, near_rows

# Specks smaller than this are sensor noise at any resolution. It is the only size given in pixels.
SPECK = 4


@dataclass
class Params:
    threshold: str = "soil"      # "soil" or "otsu"
    k: float = 4.0               # soil threshold: how many soil-sigmas greener than the soil
    min_offset: float = 0.04     # soil threshold: never less than this much greener
    close: float = 0.0           # closing radius, in plant sizes, to join the leaves of one plant
    floor: float = 0.25          # blobs under this share of the plant area are dropped
    split: float = 1.8           # blobs over this many plant areas are split
    peak: float = 0.6            # least distance between two plant centres in one blob, in plant sizes
    rows: bool = False           # keep only detections on the sown rows
    row_tolerance: float = 1.0   # how far from a row line a plant may sit, in plant sizes
    row_min: float = 0.3         # a row needs this share of the strongest row's plants

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Detection:
    points: np.ndarray                       # N x 2, x then y, in pixels
    areas: np.ndarray                        # N, in pixels
    plant_area: float                        # the plant area measured from the picture, in pixels
    threshold: float
    mask: np.ndarray                         # the cleaned plant mask
    exg: np.ndarray
    valid: np.ndarray
    merged_share: float = 0.0                # share of the green area that sat in blobs large enough to split
    off_rows: int = 0                        # detections the row filter removed
    rows: dict = field(default_factory=dict)

    @property
    def size(self) -> float:
        """Side of a square with the plant's area: the unit every relative setting is measured in."""
        return float(np.sqrt(self.plant_area)) if self.plant_area > 0 else 0.0


def plant_area_of(areas: np.ndarray, floor: float) -> float:
    """The typical plant's area, measured without labels.

    Half of the green area sits in blobs at least as large as the area-weighted median, which specks
    cannot move. Blobs under `floor` times that are set aside as noise or weeds, and the plain median
    of the rest is the plant.
    """
    areas = np.asarray(areas, dtype=np.float64)
    if areas.size == 0:
        return 0.0
    order = np.sort(areas)
    cum = np.cumsum(order)
    weighted_median = order[int(np.searchsorted(cum, cum[-1] / 2.0))]
    kept = areas[areas >= floor * weighted_median]
    return float(np.median(kept))


def _components(mask: np.ndarray):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels, stats[1:], centroids[1:]            # row 0 is the background


def _split(blob: np.ndarray, plant_area: float, peak: float) -> list[tuple[float, float, int]]:
    """Split one blob into plants with a watershed on its distance transform. Returns (x, y, area) per plant."""
    area = int(blob.sum())
    size = np.sqrt(plant_area)
    padded = np.pad(blob.astype(np.uint8), 1)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    dist = cv2.GaussianBlur(dist, (0, 0), max(1.0, 0.15 * size))
    reach = max(3, int(round(peak * size)) | 1)
    is_peak = (dist == cv2.dilate(dist, np.ones((reach, reach), np.uint8))) & (padded > 0) & (dist > 0.3 * dist.max())
    n, peak_labels, _, peak_centres = cv2.connectedComponentsWithStats(is_peak.astype(np.uint8), connectivity=8)
    centres = peak_centres[1:]
    if len(centres) > 1:
        # Never more plants than the blob's area can hold.
        heights = np.array([dist[int(round(cy)), int(round(cx))] for cx, cy in centres])
        most = max(2, int(round(area / plant_area)))
        centres = centres[np.argsort(-heights)[:most]]
    if len(centres) <= 1:
        ys, xs = np.nonzero(blob)
        return [(float(xs.mean()), float(ys.mean()), area)]
    markers = np.zeros(padded.shape, np.int32)
    markers[padded == 0] = len(centres) + 1                       # everything outside the blob is one basin
    for i, (cx, cy) in enumerate(centres, start=1):
        cv2.circle(markers, (int(round(cx)), int(round(cy))), 1, i, -1)
    markers[padded == 0] = len(centres) + 1
    relief = (255 - cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
    cv2.watershed(cv2.merge([relief, relief, relief]), markers)
    out = []
    for i in range(1, len(centres) + 1):
        ys, xs = np.nonzero((markers == i) & (padded > 0))
        if xs.size:
            out.append((float(xs.mean()) - 1, float(ys.mean()) - 1, int(xs.size)))
    return out


def detect(bgr: np.ndarray, params: Params | None = None) -> Detection:
    """Find one point per plant in a BGR picture."""
    p = params or Params()
    bgr = cv2.GaussianBlur(bgr, (3, 3), 0)
    mask, exg, valid, threshold = plant_mask(bgr, p.threshold, p.k, p.min_offset)
    empty = Detection(np.zeros((0, 2)), np.zeros(0), 0.0, threshold, mask, exg, valid)

    labels, stats, _ = _components(mask)
    if len(stats) == 0:
        return empty
    specks = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < SPECK) + 1
    if specks.size:
        mask = mask & ~np.isin(labels, specks)
    areas = stats[stats[:, cv2.CC_STAT_AREA] >= SPECK, cv2.CC_STAT_AREA]
    plant_area = plant_area_of(areas, p.floor)
    if plant_area <= 0:
        return empty

    if p.close > 0:
        r = int(round(p.close * np.sqrt(plant_area)))
        if r >= 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool) & valid
    labels, stats, centroids = _components(mask)
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    plant_area = plant_area_of(areas, p.floor)

    keep = areas >= p.floor * plant_area
    big = keep & (areas > p.split * plant_area)
    kept_area = float(areas[keep].sum())
    merged_share = float(areas[big].sum() / kept_area) if kept_area else 0.0

    points, sizes = [], []
    for i in np.flatnonzero(keep):
        if not big[i]:
            points.append(centroids[i])
            sizes.append(areas[i])
            continue
        x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        for px, py, a in _split(labels[y:y + h, x:x + w] == i + 1, plant_area, p.peak):
            points.append((px + x, py + y))
            sizes.append(a)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    sizes = np.asarray(sizes, dtype=np.float64)
    if (~keep).any():
        mask = mask & ~np.isin(labels, np.flatnonzero(~keep) + 1)

    out = Detection(points, sizes, plant_area, threshold, mask, exg, valid, merged_share)
    if p.rows and len(points):
        rows = find_rows(points, out.size, p.row_min)
        on = near_rows(points, rows, p.row_tolerance * out.size)
        out.rows = rows
        out.off_rows = int((~on).sum())
        out.points, out.areas = points[on], sizes[on]
    return out
