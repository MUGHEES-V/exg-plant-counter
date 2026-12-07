"""Write the detections out: a CSV, GeoJSON points, COCO keypoints over tiles, and an overlay picture."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

WORLD_FILE_ENDINGS = (".pgw", ".pngw", ".jgw", ".jpgw", ".tfw", ".tifw", ".wld")


def read_world_file(path: Path) -> tuple[float, float, float, float, float, float]:
    """Read the six numbers of a world file: A, D, B, E, C, F.

    map_x = A * column + B * row + C and map_y = D * column + E * row + F, where (column, row) is the
    centre of a pixel and the centre of the top-left pixel is (0, 0).
    """
    numbers = [float(line.replace(",", ".")) for line in Path(path).read_text().split()]
    if len(numbers) != 6:
        raise ValueError(f"{path}: a world file has six numbers, this one has {len(numbers)}")
    a, d, b, e, c, f = numbers
    return a, d, b, e, c, f


def find_world_file(image: Path) -> Path | None:
    image = Path(image)
    for ending in WORLD_FILE_ENDINGS:
        candidate = image.with_suffix(ending)
        if candidate.exists():
            return candidate
    return None


def to_map(points: np.ndarray, world) -> np.ndarray:
    """Pixel coordinates to map coordinates.

    Detections use the same convention as a world file: x runs right, y runs down, and the centre of
    the top-left pixel is (0, 0).
    """
    a, d, b, e, c, f = world
    col, row = points[:, 0], points[:, 1]
    return np.column_stack([a * col + b * row + c, d * col + e * row + f])


def write_csv(path: Path, points: np.ndarray, areas: np.ndarray, world=None) -> None:
    mapped = to_map(points, world) if world is not None else None
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["id", "x_px", "y_px", "area_px", "size_px"] + (["map_x", "map_y"] if world is not None else []))
        for i, ((x, y), a) in enumerate(zip(points, areas)):
            row = [i + 1, f"{x:.2f}", f"{y:.2f}", int(a), f"{np.sqrt(a):.2f}"]
            if mapped is not None:
                row += [repr(float(mapped[i, 0])), repr(float(mapped[i, 1]))]
            w.writerow(row)


def write_geojson(path: Path, points: np.ndarray, areas: np.ndarray, world=None, crs: str | None = None) -> None:
    """One point per plant. With a world file the coordinates are map coordinates; without one they are
    pixels with y pointing up (so the layer is not mirrored in a GIS) and the file says so."""
    if world is not None:
        coords = to_map(points, world)
    else:
        coords = np.column_stack([points[:, 0], -points[:, 1]])
    out = {
        "type": "FeatureCollection",
        "name": "plants",
        "coordinates": "map" if world is not None else "pixel, y up",
        "features": [
            {"type": "Feature", "properties": {"id": i + 1, "area_px": int(a)},
             "geometry": {"type": "Point", "coordinates": [float(c[0]), float(c[1])]}}
            for i, (c, a) in enumerate(zip(coords, areas))
        ],
    }
    if crs:
        out["crs"] = {"type": "name", "properties": {"name": crs}}
    Path(path).write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")


def tiles(width: int, height: int, tile: int):
    """Yield (x, y, w, h) covering the picture without overlap, left to right, top to bottom."""
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            yield x, y, min(tile, width - x), min(tile, height - y)


def coco_keypoints(image_name: str, width: int, height: int, points: np.ndarray, tile: int = 1024) -> dict:
    """COCO keypoints, one tile per image entry, so the points can be opened and corrected in an annotation tool.

    Every plant is one annotation with one keypoint. A plant belongs to the tile its point falls in.
    """
    stem = Path(image_name).stem
    out = {
        "images": [], "annotations": [],
        "categories": [{"id": 1, "name": "plant", "keypoints": ["centre"], "skeleton": []}],
    }
    next_id = 1
    for n, (x, y, w, h) in enumerate(tiles(width, height, tile), start=1):
        out["images"].append({"id": n, "file_name": f"{stem}_x{x}_y{y}.png", "width": w, "height": h,
                              "source": image_name, "offset_x": x, "offset_y": y})
        inside = (points[:, 0] >= x) & (points[:, 0] < x + w) & (points[:, 1] >= y) & (points[:, 1] < y + h)
        for px, py in points[inside]:
            kx, ky = round(float(px - x), 2), round(float(py - y), 2)
            out["annotations"].append({"id": next_id, "image_id": n, "category_id": 1, "iscrowd": 0, "num_keypoints": 1,
                                       "keypoints": [kx, ky, 2], "bbox": [kx, ky, 0, 0], "area": 0})
            next_id += 1
    return out


def write_tiles(folder: Path, bgr: np.ndarray, image_name: str, tile: int = 1024) -> int:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(image_name).stem
    n = 0
    for x, y, w, h in tiles(bgr.shape[1], bgr.shape[0], tile):
        ok, data = cv2.imencode(".png", bgr[y:y + h, x:x + w])
        if ok:
            data.tofile(str(folder / f"{stem}_x{x}_y{y}.png"))
            n += 1
    return n


def overlay(bgr: np.ndarray, points: np.ndarray, mask: np.ndarray | None = None, boxes: np.ndarray | None = None) -> np.ndarray:
    """The picture with the plant mask outlined, each detection as a dot, and the labelled boxes if given."""
    out = bgr.copy()
    if mask is not None:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, (255, 255, 0), 1)
    if boxes is not None:
        for x, y, w, h in np.asarray(boxes).reshape(-1, 4):
            cv2.rectangle(out, (int(x), int(y)), (int(x + w), int(y + h)), (255, 255, 255), 1)
    r = max(2, int(round(min(out.shape[:2]) / 250)))
    for x, y in points:
        cv2.circle(out, (int(round(x)), int(round(y))), r + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, (int(round(x)), int(round(y))), r, (0, 0, 255), -1, cv2.LINE_AA)
    return out
