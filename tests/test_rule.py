"""The rule module and the command line, on drawn pictures. No dataset needed."""
import json

import cv2
import numpy as np

from exgcount import cli
from exgcount.detect import Params
from exgcount.evaluate import measure_set
from exgcount.rule import FIT, FROZEN, RULE, holds, verdict
from synthetic import field


def test_frozen_settings_load_as_params():
    assert set(FROZEN) == {"index", "index_and_rows"}
    assert Params(**FROZEN["index"]).rows is False
    assert Params(**FROZEN["index_and_rows"]).rows is True


def test_the_two_variants_differ_only_in_the_row_settings():
    a, b = dict(FROZEN["index"]), dict(FROZEN["index_and_rows"])
    for k in ("rows", "row_tolerance", "row_min"):
        a.pop(k), b.pop(k)
    assert a == b


def test_rule_uses_only_the_measurements_named_in_the_protocol():
    assert 1 <= len(RULE) <= 2
    assert {c["measure"] for c in RULE} <= {"separation", "size", "merged", "off_rows"}
    assert all(c["op"] in ("<=", ">=") for c in RULE)
    assert FIT["right"] <= FIT["sessions"]


def test_verdict_needs_every_condition():
    rule = [{"measure": "merged", "op": "<=", "threshold": 0.3}, {"measure": "separation", "op": ">=", "threshold": 2.0}]
    ok, lines = verdict({"merged": 0.1, "separation": 2.5}, rule)
    assert ok and len(lines) == 2 and not any("not met" in line for line in lines)
    ok, lines = verdict({"merged": 0.4, "separation": 2.5}, rule)
    assert not ok and sum("not met" in line for line in lines) == 1
    assert holds(rule[0], {"merged": 0.3}) and holds(rule[1], {"separation": 2.0})      # edges count as met


def test_measure_set_pools_the_row_share():
    one = {"separation": 3.0, "size": 20.0, "merged": 0.1, "green": 0.05, "dropped": 0, "kept": 90}
    two = {"separation": 5.0, "size": 40.0, "merged": 0.3, "green": 0.15, "dropped": 10, "kept": 0}
    m = measure_set([one, two])
    assert m["off_rows"] == 0.1                  # 10 of 100, not the median of 0% and 100%
    assert m["size"] == 30.0


def _write(path, bgr):
    ok, data = cv2.imencode(".png", bgr)
    assert ok
    data.tofile(str(path))


def test_count_command_writes_every_output(tmp_path, capsys):
    bgr, centres, _ = field(seed=3)
    _write(tmp_path / "plot.png", bgr)
    (tmp_path / "plot.pgw").write_text("0.01\n0\n0\n-0.01\n500000\n4000000\n")
    out = tmp_path / "out"
    assert cli.main(["count", str(tmp_path / "plot.png"), "--out", str(out), "--tiles", "--tile", "256"]) == 0
    for name in ("plants.csv", "plants.geojson", "plants.coco.json", "overlay.jpg"):
        assert (out / name).stat().st_size > 0
    assert any((out / "tiles").iterdir())
    points = json.loads((out / "plants.geojson").read_text())["features"]
    assert abs(len(points) - len(centres)) <= max(2, len(centres) // 10)
    assert "map, from plot.pgw" in capsys.readouterr().out


def test_measure_command_prints_the_rule(tmp_path, capsys):
    bgr, _, _ = field(seed=4)
    _write(tmp_path / "a.png", bgr)
    assert cli.main(["measure", str(tmp_path / "a.png")]) == 0
    text = capsys.readouterr().out
    assert "The rule says:" in text and "Read the README" in text
