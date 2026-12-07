import csv
import json

import numpy as np
import pytest

from exgcount.detect import Params, detect
from exgcount.export import (coco_keypoints, find_world_file, overlay, read_world_file, tiles, to_map, write_csv,
                             write_geojson, write_tiles)

from synthetic import field

# A north-up world file: 2.5 mm pixels, top-left pixel centre at (500000, 3480000).
NORTH_UP = (0.0025, 0.0, 0.0, -0.0025, 500000.0, 3480000.0)


def test_world_file_is_read_in_its_own_order(tmp_path):
    f = tmp_path / "field.pgw"
    f.write_text("0.0025\n0.0\n0.0\n-0.0025\n500000.0\n3480000.0\n")
    assert read_world_file(f) == NORTH_UP
    (tmp_path / "field.png").write_bytes(b"")
    assert find_world_file(tmp_path / "field.png") == f
    assert find_world_file(tmp_path / "other.png") is None
    bad = tmp_path / "bad.pgw"
    bad.write_text("1\n2\n3\n")
    with pytest.raises(ValueError):
        read_world_file(bad)


def test_pixels_become_map_coordinates():
    pts = np.array([[0.0, 0.0], [400.0, 0.0], [0.0, 400.0]])
    m = to_map(pts, NORTH_UP)
    assert m[0] == pytest.approx([500000.0, 3480000.0])
    assert m[1] == pytest.approx([500001.0, 3480000.0])           # 400 pixels east is one metre east
    assert m[2] == pytest.approx([500000.0, 3479999.0])           # 400 pixels down is one metre south


def test_a_rotated_world_file():
    # Columns run north-east, rows run south-east: the picture is turned 45 degrees.
    k = 0.01 / np.sqrt(2)
    world = (k, k, k, -k, 100.0, 200.0)
    m = to_map(np.array([[10.0, 0.0], [0.0, 10.0]]), world)
    assert m[0] == pytest.approx([100.0 + 10 * k, 200.0 + 10 * k])
    assert m[1] == pytest.approx([100.0 + 10 * k, 200.0 - 10 * k])


def test_csv_and_geojson(tmp_path):
    pts = np.array([[10.5, 20.25], [300.0, 40.0]])
    areas = np.array([100.0, 64.0])
    write_csv(tmp_path / "p.csv", pts, areas, NORTH_UP)
    rows = list(csv.DictReader(open(tmp_path / "p.csv", encoding="utf-8")))
    assert [r["id"] for r in rows] == ["1", "2"]
    assert rows[0]["area_px"] == "100" and rows[0]["size_px"] == "10.00"
    assert float(rows[1]["map_x"]) == pytest.approx(500000.75)
    assert float(rows[1]["map_y"]) == pytest.approx(3479999.9)

    write_csv(tmp_path / "q.csv", pts, areas)
    assert "map_x" not in open(tmp_path / "q.csv", encoding="utf-8").readline()

    write_geojson(tmp_path / "p.geojson", pts, areas, NORTH_UP, "EPSG:32643")
    g = json.loads((tmp_path / "p.geojson").read_text(encoding="utf-8"))
    assert g["coordinates"] == "map" and g["crs"]["properties"]["name"] == "EPSG:32643"
    assert g["features"][1]["geometry"]["coordinates"] == pytest.approx([500000.75, 3479999.9])

    write_geojson(tmp_path / "q.geojson", pts, areas)
    g = json.loads((tmp_path / "q.geojson").read_text(encoding="utf-8"))
    assert g["coordinates"] == "pixel, y up" and "crs" not in g
    assert g["features"][0]["geometry"]["coordinates"] == [10.5, -20.25]


def test_tiles_cover_the_picture_once():
    seen = np.zeros((700, 1500), int)
    for x, y, w, h in tiles(1500, 700, 512):
        seen[y:y + h, x:x + w] += 1
    assert (seen == 1).all()


def test_every_plant_lands_in_exactly_one_tile():
    img, centres, _ = field(width=1300, height=700, rows=(150, 350, 550), seed=11)
    d = detect(img, Params())
    coco = coco_keypoints("plot.png", img.shape[1], img.shape[0], d.points, tile=512)
    assert len(coco["images"]) == 3 * 2
    assert len(coco["annotations"]) == len(d.points)
    by_id = {im["id"]: im for im in coco["images"]}
    back = []
    for a in coco["annotations"]:
        im = by_id[a["image_id"]]
        x, y, v = a["keypoints"]
        assert 0 <= x < im["width"] and 0 <= y < im["height"] and v == 2
        back.append((x + im["offset_x"], y + im["offset_y"]))
    back = np.array(back)
    for x, y in d.points:                                          # tile coordinates lead back to the picture
        assert np.hypot(back[:, 0] - x, back[:, 1] - y).min() < 0.01
    assert coco["categories"][0]["keypoints"] == ["centre"]


def test_tile_pictures_match_the_coco_names(tmp_path):
    img, _, _ = field(width=1100, height=600, seed=12)
    n = write_tiles(tmp_path / "tiles", img, "plot.png", tile=512)
    coco = coco_keypoints("plot.png", img.shape[1], img.shape[0], np.zeros((0, 2)), tile=512)
    assert n == len(coco["images"]) == 6
    assert sorted(p.name for p in (tmp_path / "tiles").iterdir()) == sorted(im["file_name"] for im in coco["images"])


def test_overlay_keeps_the_size_and_marks_the_plants():
    img, _, boxes = field(seed=13)
    d = detect(img, Params())
    o = overlay(img, d.points, d.mask, boxes)
    assert o.shape == img.shape and (o != img).any()
    x, y = np.round(d.points[0]).astype(int)
    assert tuple(o[y, x]) == (0, 0, 255)                          # a red dot on the first plant
